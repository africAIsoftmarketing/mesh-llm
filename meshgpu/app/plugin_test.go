package main

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"
)

// fake host: sends one request envelope and reads one answer
func hostCall(t *testing.T, c net.Conn, reqID uint64, payload int, body []byte) envelope {
	t.Helper()
	b := pbUint(nil, 1, pluginProtocolVersion)
	b = pbUint(b, 3, reqID)
	b = pbBytes(b, payload, body)
	_ = c.SetDeadline(time.Now().Add(3 * time.Second))
	if err := writeFrame(c, b); err != nil {
		t.Fatal(err)
	}
	raw, err := readFrame(c)
	if err != nil {
		t.Fatal(err)
	}
	e, err := decodeEnvelope(raw)
	if err != nil {
		t.Fatal(err)
	}
	if e.requestID != reqID || e.version != pluginProtocolVersion || e.pluginID != nodePluginName {
		t.Fatalf("enveloppe de réponse : %+v", e)
	}
	return e
}

func fieldsOf(t *testing.T, b []byte) map[int]pbField {
	fs, err := pbParse(b)
	if err != nil {
		t.Fatal(err)
	}
	m := map[int]pbField{}
	for _, f := range fs {
		m[f.num] = f
	}
	return m
}

func TestPluginProtocol(t *testing.T) {
	host, plugin := net.Pipe()
	healthy := true
	done := make(chan error, 1)
	go func() {
		done <- servePluginProtocol(plugin, nodePluginName, func() (bool, string) { return healthy, "état" })
	}()

	// InitializeRequest{host_protocol_version=3}
	e := hostCall(t, host, 7, fInitializeRequest, pbUint(nil, 1, 3))
	if e.payload != fInitializeResponse {
		t.Fatalf("InitializeResponse attendue, reçu champ %d", e.payload)
	}
	f := fieldsOf(t, e.body)
	if string(f[1].bytes) != nodePluginName || f[2].u != pluginProtocolVersion {
		t.Fatalf("plugin_id / version : %+v", f)
	}
	var info map[string]any // must deserialize as rmcp ServerConfig
	if err := json.Unmarshal(f[4].bytes, &info); err != nil || info["protocolVersion"] == nil || info["capabilities"] == nil || info["serverInfo"] == nil {
		t.Fatalf("server_info_json : %s", f[4].bytes)
	}

	e = hostCall(t, host, 8, fHealthRequest, nil)
	if e.payload != fHealthResponse || fieldsOf(t, e.body)[1].u != healthOK {
		t.Fatalf("santé OK attendue : %+v", e)
	}
	healthy = false
	if e = hostCall(t, host, 9, fHealthRequest, nil); fieldsOf(t, e.body)[1].u != healthUnhealthy {
		t.Fatal("santé dégradée non signalée")
	}
	if e = hostCall(t, host, 10, fRPCRequest, pbString(nil, 1, "tools/list")); e.payload != fErrorResponse {
		t.Fatalf("ErrorResponse attendue pour une requête inconnue : %d", e.payload)
	}
	if e = hostCall(t, host, 11, fShutdownRequest, nil); e.payload != fShutdownResponse {
		t.Fatalf("ShutdownResponse attendue : %d", e.payload)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("le plugin ne s'arrête pas après ShutdownRequest")
	}
}

func TestPBRoundTrip(t *testing.T) {
	b := errorResponse(-32601, "x")
	f := fieldsOf(t, b)
	if int32(int64(f[1].u)) != -32601 || string(f[2].bytes) != "x" {
		t.Fatalf("%+v", f)
	}
	enc := encodeEnvelope("p", 1<<40, fShutdownResponse, nil)
	e, err := decodeEnvelope(enc)
	if err != nil || e.requestID != 1<<40 || e.payload != fShutdownResponse || e.pluginID != "p" {
		t.Fatalf("%+v %v", e, err)
	}
}

// fakeMeshConsole mimics mesh-llm v0.80.0's owner-control routes.
func fakeMeshConsole(t *testing.T, bearer string, applied *map[string]any, refuse bool) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+bearer {
			w.WriteHeader(401)
			w.Write([]byte(`{"error":"owner control credential required"}`))
			return
		}
		var in map[string]any
		_ = json.NewDecoder(r.Body).Decode(&in)
		switch r.URL.Path {
		case "/api/runtime/control/get-config":
			w.Write([]byte(`{"snapshot":{"node_id":"ab","revision":41,"config_hash":"00","hostname":"gpu1",
				"config":{"version":1,"plugins":[{"name":"other","command":"/x"},{"name":"meshgpu-executor","command":"/bin/sh","args":["old"]}]}}}`))
		case "/api/runtime/control/apply-config":
			*applied = in
			// same rule as owner_control/plugin_command_approval.rs: every new or changed command is approved
			cfg := in["config"].(map[string]any)
			ok := !refuse
			for _, p := range cfg["plugins"].([]any) {
				m := p.(map[string]any)
				if m["name"] != nodePluginName {
					continue
				}
				found := false
				for _, a := range in["plugin_command_approvals"].([]any) {
					ap := a.(map[string]any)
					if ap["plugin"] == m["name"] && ap["command"] == m["command"] &&
						reflect.DeepEqual(ap["invocation"].(map[string]any)["args"], m["args"]) {
						found = true
					}
				}
				ok = ok && found
			}
			if !ok {
				w.Write([]byte(`{"success":false,"current_revision":41,"error":"executable plugin command changes require separate approval: meshgpu-executor","diagnostics":[]}`))
				return
			}
			w.Write([]byte(`{"success":true,"current_revision":42,"config_hash":"11","apply_mode":"live","diagnostics":[]}`))
		default:
			w.WriteHeader(404)
		}
	}))
}

func TestDeployNode(t *testing.T) {
	dir := t.TempDir()
	tokFile := filepath.Join(dir, "owner-control-token-v2")
	_ = os.WriteFile(tokFile, []byte("owner-tok\n"), 0o600)
	var applied map[string]any
	srv := fakeMeshConsole(t, "owner-tok", &applied, false)
	defer srv.Close()
	o := DeployOptions{Console: srv.URL, Endpoint: "node-ab", BundleURL: "https://example.invalid/b.tgz",
		SHA256: strings.Repeat("c", 64), OwnerTokenFile: tokFile}
	res, err := deployNode(o)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pin) != 64 || len(res.Token) < 16 || res.Revision != 41 {
		t.Fatalf("%+v", res)
	}
	if applied["expected_revision"].(float64) != 41 || applied["endpoint"] != "node-ab" {
		t.Fatalf("requête : %v", applied)
	}
	plugins := applied["config"].(map[string]any)["plugins"].([]any)
	if len(plugins) != 2 || plugins[0].(map[string]any)["name"] != "other" {
		t.Fatalf("les autres plugins du nœud doivent être conservés : %v", plugins)
	}
	entry := plugins[1].(map[string]any)
	if entry["startup"].(map[string]any)["connect_timeout_secs"].(float64) < 600 {
		t.Fatal("délai de connexion du plugin trop court pour le premier téléchargement")
	}
	script := entry["args"].([]any)[1].(string)
	if !strings.Contains(script, res.Token) || !strings.Contains(script, "BEGIN EC PRIVATE KEY") {
		t.Fatal("secret et certificat attendus dans l'amorce")
	}
	// wrong owner token -> clear 401 error
	o.OwnerTokenFile = filepath.Join(dir, "missing")
	if _, err := deployNode(o); err == nil {
		t.Fatal("jeton owner-control absent accepté")
	}
	_ = os.WriteFile(o.OwnerTokenFile, []byte("bad"), 0o600)
	if _, err := deployNode(o); err == nil || !strings.Contains(err.Error(), "401") {
		t.Fatalf("401 attendu : %v", err)
	}
	// success:false with HTTP 200 must be an error
	srv2 := fakeMeshConsole(t, "owner-tok", &applied, true)
	defer srv2.Close()
	o.Console, o.OwnerTokenFile = srv2.URL, tokFile
	if _, err := deployNode(o); err == nil || !strings.Contains(err.Error(), "refusé") {
		t.Fatalf("refus du nœud non détecté : %v", err)
	}
}

// The bootstrap script must be valid POSIX sh.
func TestBootstrapSyntax(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("sh absent")
	}
	sh, err := exec.LookPath("sh")
	if err != nil {
		t.Skip("sh absent")
	}
	c, k, _ := newNodeCert()
	s := nodeBootstrap("https://x/b.tgz", strings.Repeat("a", 64), "tok0123456789abcdef", 7443, c, k)
	if out, err := exec.Command(sh, "-n", "-c", s).CombinedOutput(); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if pin, err := pemFingerprint(c); err != nil || len(pin) != 64 {
		t.Fatal(err)
	}
	if r := redactRequest(s); strings.Contains(r, "tok0123456789abcdef") || strings.Contains(r, "BEGIN EC PRIVATE KEY") {
		t.Fatal("secret visible après masquage")
	}
	_ = io.Discard
}
