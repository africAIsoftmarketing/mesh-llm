package main

// deploy-node: pushes the MeshGPU node executor to one of the owner's mesh-llm nodes with
// owner-control (choice 5.1 b). Contract checked against mesh-llm v0.80.0 sources:
//   - routes POST /api/runtime/control/get-config and /apply-config on the local console
//     (mesh/crates/mesh-llm/src/commands/runtime.rs: run_control_get_config, run_control_apply_config);
//   - both require a loopback caller AND "Authorization: Bearer <owner-control token>", the token being
//     read from ~/.mesh-llm/owner-control-token-v2 or $MESH_LLM_OWNER_CONTROL_TOKEN_FILE
//     (mesh-llm-commands/src/owner_control.rs; host check: api/routes/runtime.rs ensure_owner_control_caller);
//   - get-config answers {"snapshot":{"revision","config",...}} (runtime.rs local_control_snapshot_payload);
//   - apply-config answers HTTP 200 with {"success":false,"error",...} on refusal;
//   - a new or changed plugin command must be listed in "plugin_command_approvals"
//     (mesh/owner_control/plugin_command_approval.rs), otherwise the apply is rejected.

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// Node executor delivered as a mesh-llm plugin pushed with owner-control apply-config (choice 5.1 b).
const nodePluginName = "meshgpu-executor"

// Set at build time by build-windows-app.yml (-X main.nodeBundleURL=... -X main.nodeBundleSHA256=...).
var (
	nodeBundleURL    = ""
	nodeBundleSHA256 = ""
)

var tokenRe = regexp.MustCompile(`^[A-Za-z0-9._-]{16,128}$`)

// nodeBootstrap is the plugin command (/bin/sh -c). It downloads the pinned executor bundle once
// (SHA-256 checked, binaries only, never weights), writes the tunnel secret and certificate (0600),
// then exec's "meshgpu node-plugin", which speaks the mesh-llm plugin protocol and supervises
// ggml-rpc-server (127.0.0.1 only) behind the TLS 1.3 tunnel. exec replaces the shell, so the
// script (and the secrets in it) leaves the process list as soon as the bundle is in place.
func nodeBootstrap(url, sum, token string, port int, certPEM, keyPEM []byte) string {
	return fmt.Sprintf(`set -eu
umask 077
D="$HOME/.meshgpu/node-%[2]s"
mkdir -p "$D/tls" "$D/cache"
if [ ! -x "$D/node/meshgpu" ] || [ ! -x "$D/node/ggml-rpc-server" ]; then
  T="$D/bundle.tgz"
  if command -v curl >/dev/null 2>&1; then curl -fsSL "%[1]s" -o "$T"; else wget -q -O "$T" "%[1]s"; fi
  echo "%[3]s  $T" | sha256sum -c - >/dev/null
  tar xzf "$T" -C "$D"
  rm -f "$T"
fi
printf '%%s' '%[4]s' > "$D/token"
cat > "$D/tls/node.crt" <<'MESHGPU_PEM'
%[6]sMESHGPU_PEM
cat > "$D/tls/node.key" <<'MESHGPU_PEM'
%[7]sMESHGPU_PEM
exec "$D/node/meshgpu" node-plugin --dir "$D/node" --listen "0.0.0.0:%[5]d" 2>>"$D/plugin.log"`,
		url, sum[:16], sum, token, port, certPEM, keyPEM)
}

// executorPluginEntry is the mesh-llm [[plugin]] entry (mesh-llm-config/src/model.rs: PluginConfigEntry).
// The first start downloads the bundle before the plugin can connect: the default 10 s connect
// timeout (plugin/startup.rs) is raised.
func executorPluginEntry(script string) map[string]any {
	return map[string]any{
		"name": nodePluginName, "enabled": true, "command": "/bin/sh", "args": []string{"-c", script},
		"startup": map[string]any{"connect_timeout_secs": 900, "init_timeout_secs": 60},
	}
}

// mergeExecutorPlugin replaces or appends the MeshGPU plugin entry in a mesh-llm config object.
func mergeExecutorPlugin(cfg map[string]any, entry map[string]any) map[string]any {
	plugins, _ := cfg["plugins"].([]any)
	out := []any{}
	for _, p := range plugins {
		if m, ok := p.(map[string]any); ok && m["name"] == nodePluginName {
			continue
		}
		out = append(out, p)
	}
	cfg["plugins"] = append(out, entry)
	return cfg
}

func ownerTokenPath() string {
	if p := os.Getenv("MESH_LLM_OWNER_CONTROL_TOKEN_FILE"); p != "" {
		return p
	}
	h, _ := os.UserHomeDir()
	return filepath.Join(h, ".mesh-llm", "owner-control-token-v2")
}

func postOwner(url, bearer string, body any) (map[string]any, error) {
	b, _ := json.Marshal(body)
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+bearer)
	c := &http.Client{Timeout: 60 * time.Second}
	r, err := c.Do(req)
	if err != nil {
		return nil, fmt.Errorf("console mesh-llm injoignable (%s) : %w", url, err)
	}
	defer r.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 8<<20))
	switch {
	case r.StatusCode == http.StatusUnauthorized:
		return nil, fmt.Errorf("HTTP 401 : jeton owner-control refusé (lancer deploy-node sur la machine propriétaire, fichier %s)", ownerTokenPath())
	case r.StatusCode == http.StatusForbidden:
		return nil, fmt.Errorf("HTTP 403 : la console n'accepte que les appels locaux (127.0.0.1) : %s", raw)
	case r.StatusCode >= 300:
		return nil, fmt.Errorf("HTTP %d : %s", r.StatusCode, raw)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("réponse non JSON : %.200s", raw)
	}
	return m, nil
}

type DeployOptions struct {
	Console        string `json:"console"`
	Endpoint       string `json:"endpoint"`
	BundleURL      string `json:"bundle_url"`
	SHA256         string `json:"sha256"`
	Token          string `json:"token"`
	Port           int    `json:"port"`
	OwnerTokenFile string `json:"owner_token_file"`
	DryRun         bool   `json:"dry_run"`
}

type DeployResult struct {
	Pin      string         `json:"pin"`
	Token    string         `json:"-"`
	Revision uint64         `json:"revision"`
	Request  map[string]any `json:"-"`
	Response map[string]any `json:"response,omitempty"`
}

// buildDeployRequest turns a get-config snapshot into the apply-config request (with the command approval).
func buildDeployRequest(o DeployOptions, snapshot map[string]any, certPEM, keyPEM []byte) (map[string]any, uint64, error) {
	cfg, _ := snapshot["config"].(map[string]any)
	if cfg == nil {
		return nil, 0, errors.New("get-config : configuration absente du snapshot (refus d'écraser la configuration du nœud)")
	}
	revF, ok := snapshot["revision"].(float64)
	if !ok {
		return nil, 0, errors.New("get-config : révision absente du snapshot")
	}
	script := nodeBootstrap(o.BundleURL, o.SHA256, o.Token, o.Port, certPEM, keyPEM)
	entry := executorPluginEntry(script)
	req := map[string]any{
		"endpoint":          o.Endpoint,
		"expected_revision": uint64(revF),
		"config":            mergeExecutorPlugin(cfg, entry),
		"plugin_command_approvals": []any{map[string]any{
			"plugin": nodePluginName, "command": "/bin/sh",
			"invocation": map[string]any{"args": entry["args"]},
		}},
	}
	return req, uint64(revF), nil
}

func deployNode(o DeployOptions) (DeployResult, error) {
	var res DeployResult
	if o.Console == "" {
		o.Console = "http://127.0.0.1:3131"
	}
	if o.BundleURL == "" {
		o.BundleURL = nodeBundleURL
	}
	if o.SHA256 == "" {
		o.SHA256 = nodeBundleSHA256
	}
	if o.Port == 0 {
		o.Port = 7443
	}
	o.SHA256 = strings.ToLower(strings.TrimSpace(o.SHA256))
	if o.Token == "" {
		b := make([]byte, 24)
		_, _ = rand.Read(b)
		o.Token = hex.EncodeToString(b)
	}
	switch {
	case strings.TrimSpace(o.Endpoint) == "":
		return res, errors.New("identifiant owner-control du nœud (--endpoint) requis")
	case !strings.HasPrefix(o.BundleURL, "https://"):
		return res, errors.New("URL HTTPS du paquet meshgpu-node-executor requise (--bundle-url)")
	case !regexp.MustCompile(`^[0-9a-f]{64}$`).MatchString(o.SHA256):
		return res, errors.New("empreinte SHA-256 du paquet requise (64 caractères hexadécimaux, voir la Release)")
	case !tokenRe.MatchString(o.Token):
		return res, errors.New("secret du tunnel : 16 à 128 caractères parmi A-Z a-z 0-9 . _ -")
	}
	certPEM, keyPEM, err := newNodeCert()
	if err != nil {
		return res, err
	}
	pin, _ := pemFingerprint(certPEM)
	res.Pin, res.Token = pin, o.Token

	tokFile := o.OwnerTokenFile
	if tokFile == "" {
		tokFile = ownerTokenPath()
	}
	ob, err := os.ReadFile(tokFile)
	if err != nil && !o.DryRun {
		return res, fmt.Errorf("jeton owner-control illisible (%s) : lancez deploy-node sur la machine où tourne votre mesh-llm propriétaire : %w", tokFile, err)
	}
	bearer := strings.TrimSpace(string(ob))

	var snapshot map[string]any
	if o.DryRun && bearer == "" {
		snapshot = map[string]any{"revision": float64(0), "config": map[string]any{}}
	} else {
		cur, err := postOwner(o.Console+"/api/runtime/control/get-config", bearer, map[string]any{"endpoint": o.Endpoint})
		if err != nil {
			return res, fmt.Errorf("lecture de la configuration du nœud : %w", err)
		}
		snapshot, _ = cur["snapshot"].(map[string]any)
		if snapshot == nil {
			return res, fmt.Errorf("get-config : réponse inattendue %v", cur)
		}
	}
	req, rev, err := buildDeployRequest(o, snapshot, certPEM, keyPEM)
	if err != nil {
		return res, err
	}
	res.Request, res.Revision = req, rev
	if o.DryRun {
		return res, nil
	}
	ap, err := postOwner(o.Console+"/api/runtime/control/apply-config", bearer, req)
	if err != nil {
		return res, fmt.Errorf("apply-config : %w", err)
	}
	res.Response = ap
	if ok, _ := ap["success"].(bool); !ok {
		return res, fmt.Errorf("apply-config refusé par le nœud : %v (diagnostics : %v)", ap["error"], ap["diagnostics"])
	}
	return res, nil
}

func runDeployNode(args []string) error {
	fs := flag.NewFlagSet("deploy-node", flag.ContinueOnError)
	var o DeployOptions
	fs.StringVar(&o.Console, "console", "http://127.0.0.1:3131", "console mesh-llm locale du propriétaire")
	fs.StringVar(&o.Endpoint, "endpoint", "", "identifiant owner-control du nœud cible")
	fs.StringVar(&o.BundleURL, "bundle-url", nodeBundleURL, "URL HTTPS du paquet meshgpu-node-executor (Release)")
	fs.StringVar(&o.SHA256, "sha256", nodeBundleSHA256, "empreinte SHA-256 du paquet")
	fs.StringVar(&o.Token, "token", "", "secret partagé du tunnel (généré si absent)")
	fs.IntVar(&o.Port, "port", 7443, "port TLS du tunnel sur le nœud")
	fs.StringVar(&o.OwnerTokenFile, "owner-token-file", "", "jeton owner-control (défaut ~/.mesh-llm/owner-control-token-v2)")
	fs.BoolVar(&o.DryRun, "dry-run", false, "afficher la requête sans l'appliquer")
	nodeAddr := fs.String("node-addr", "", "hôte:port du tunnel du nœud à enregistrer dans la configuration MeshGPU")
	save := fs.Bool("save", true, "enregistrer empreinte et secret dans la configuration MeshGPU")
	if err := fs.Parse(args); err != nil {
		return err
	}
	res, err := deployNode(o)
	if o.DryRun && res.Request != nil {
		b, _ := json.MarshalIndent(res.Request, "", "  ")
		fmt.Println(string(b))
	}
	if err != nil {
		return err
	}
	if res.Response != nil {
		b, _ := json.MarshalIndent(res.Response, "", "  ")
		fmt.Println(string(b))
	}
	fmt.Printf("empreinte du certificat du nœud : %s\n", res.Pin)
	if *save && !o.DryRun {
		c := loadConfig()
		c.NodePin, c.NodeToken, c.Mode = res.Pin, res.Token, "remote"
		if *nodeAddr != "" {
			c.NodeAddr = *nodeAddr
		}
		if err := saveConfig(c); err != nil {
			return err
		}
		fmt.Println("empreinte et secret enregistrés dans la configuration MeshGPU (mode nœud).")
	} else if !o.DryRun {
		fmt.Printf("secret du tunnel : %s\n", res.Token)
	}
	return nil
}
