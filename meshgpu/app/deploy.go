package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"time"
)

// Node executor delivered as a mesh-llm plugin pushed with owner-control apply-config (choice 5.1 b).
const nodePluginName = "meshgpu-executor"

// nodeBootstrap downloads the pinned executor bundle once (sha256 checked), then runs the CUDA
// ggml-rpc-server on loopback only, behind the authenticated TLS 1.3 tunnel.
func nodeBootstrap(url, sum, token string, port int) string {
	return fmt.Sprintf(`set -eu
D="$HOME/.meshgpu/node-%[2]s"
if [ ! -x "$D/node/ggml-rpc-server" ]; then
  mkdir -p "$D"; T="$D/b.tgz"
  curl -fsSL "%[1]s" -o "$T"
  echo "%[2]s  $T" | sha256sum -c -
  tar xzf "$T" -C "$D"; rm -f "$T"
fi
cd "$D/node"; umask 077; printf %%s '%[3]s' > "$D/token"
export LD_LIBRARY_PATH="$D/node" LLAMA_CACHE="$D/cache"
./ggml-rpc-server -H 127.0.0.1 -p 50052 -c > "$D/executor.log" 2>&1 &
trap 'kill $! 2>/dev/null' EXIT
./meshgpu tunnel serve --listen 0.0.0.0:%[4]d --forward 127.0.0.1:50052 --token-file "$D/token" --cert-dir "$D/tls" 2>&1 | tee -a "$D/tunnel.log"`, url, sum, token, port)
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

func postJSON(url string, body any) (map[string]any, error) {
	b, _ := json.Marshal(body)
	c := &http.Client{Timeout: 30 * time.Second}
	r, err := c.Post(url, "application/json", bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	defer r.Body.Close()
	raw, _ := io.ReadAll(r.Body)
	if r.StatusCode >= 300 {
		return nil, fmt.Errorf("%s : HTTP %d : %s", url, r.StatusCode, raw)
	}
	var m map[string]any
	return m, json.Unmarshal(raw, &m)
}

func runDeployNode(args []string) error {
	fs := flag.NewFlagSet("deploy-node", flag.ContinueOnError)
	console := fs.String("console", "http://127.0.0.1:3131", "console mesh-llm locale (propriétaire)")
	endpoint := fs.String("endpoint", "", "identifiant du nœud cible (owner-control)")
	url := fs.String("bundle-url", "", "URL du paquet meshgpu-node-executor (Release privée ou interne)")
	sum := fs.String("sha256", "", "empreinte SHA-256 du paquet")
	token := fs.String("token", "", "secret partagé du tunnel")
	port := fs.Int("port", 7443, "port TLS du tunnel sur le nœud")
	dry := fs.Bool("dry-run", false, "afficher la configuration sans l'appliquer")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *endpoint == "" || *url == "" || len(*sum) != 64 || len(*token) < 16 {
		return errors.New("requis : --endpoint, --bundle-url, --sha256 (64 hex), --token (≥16 caractères)")
	}
	cur, err := postJSON(*console+"/api/runtime/control/get-config", map[string]any{"endpoint": *endpoint})
	if err != nil {
		return fmt.Errorf("lecture de la configuration du nœud : %w", err)
	}
	cfg, _ := cur["config"].(map[string]any)
	if cfg == nil {
		cfg = map[string]any{}
	}
	rev, _ := cur["revision"].(float64)
	entry := map[string]any{"name": nodePluginName, "enabled": true, "command": "/bin/sh",
		"args": []string{"-c", nodeBootstrap(*url, *sum, *token, *port)}}
	req := map[string]any{"endpoint": *endpoint, "expected_revision": uint64(rev), "config": mergeExecutorPlugin(cfg, entry)}
	if *dry {
		b, _ := json.MarshalIndent(req, "", "  ")
		fmt.Println(string(b))
		return nil
	}
	res, err := postJSON(*console+"/api/runtime/control/apply-config", req)
	if err != nil {
		return fmt.Errorf("apply-config refusé : %w", err)
	}
	b, _ := json.MarshalIndent(res, "", "  ")
	fmt.Println(string(b))
	fmt.Println("Si mesh-llm demande une approbation de commande de plugin, validez-la sur le nœud propriétaire.")
	return nil
}
