package main

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func freePort(t *testing.T) string {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().String()
}

// echo server standing in for the stage worker
func echoServer(t *testing.T) string {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go func() { defer c.Close(); _, _ = io.Copy(c, c) }()
		}
	}()
	return l.Addr().String()
}

func roundTrip(addr, msg string) (string, error) {
	c, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		return "", err
	}
	defer c.Close()
	_ = c.SetDeadline(time.Now().Add(3 * time.Second))
	if _, err := c.Write([]byte(msg)); err != nil {
		return "", err
	}
	buf := make([]byte, len(msg))
	_, err = io.ReadFull(c, buf)
	return string(buf), err
}

func TestTunnelPinningAndToken(t *testing.T) {
	target := echoServer(t)
	node := freePort(t)
	dir := t.TempDir()
	secret := "0123456789abcdef-secret"
	_, fp, err := loadOrCreateCert(dir)
	if err != nil {
		t.Fatal(err)
	}
	go func() { _ = tunnelServe(node, target, secret, dir) }()
	time.Sleep(200 * time.Millisecond)

	good, badPin, badTok := freePort(t), freePort(t), freePort(t)
	go func() { _ = tunnelConnect(good, node, secret, fp) }()
	go func() { _ = tunnelConnect(badPin, node, secret, strings.Repeat("0", 64)) }()
	go func() { _ = tunnelConnect(badTok, node, "wrong-secret-0123456789", fp) }()
	time.Sleep(200 * time.Millisecond)

	if got, err := roundTrip(good, "activation-frame"); err != nil || got != "activation-frame" {
		t.Fatalf("tunnel aller-retour : %q %v", got, err)
	}
	if got, err := roundTrip(badPin, "x"); err == nil && got == "x" {
		t.Fatal("empreinte incorrecte acceptée")
	}
	if got, err := roundTrip(badTok, "x"); err == nil && got == "x" {
		t.Fatal("secret incorrect accepté")
	}
}

func TestOllamaShim(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Write([]byte(`{"data":[{"id":"smollm2.gguf"}]}`))
		case "/v1/chat/completions":
			var in map[string]any
			_ = json.NewDecoder(r.Body).Decode(&in)
			if in["stream"] == true {
				w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Par\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"is\"}}]}\n\ndata: [DONE]\n\n"))
				return
			}
			w.Write([]byte(`{"choices":[{"message":{"content":"Paris"}}]}`))
		}
	}))
	defer up.Close()
	s := &ollamaShim{upstream: up.URL}
	rec := httptest.NewRecorder()
	s.tags(rec, httptest.NewRequest("GET", "/api/tags", nil))
	if !strings.Contains(rec.Body.String(), "smollm2.gguf") {
		t.Fatal(rec.Body.String())
	}
	rec = httptest.NewRecorder()
	s.chat(rec, httptest.NewRequest("POST", "/api/chat", strings.NewReader(`{"model":"m","stream":false,"messages":[{"role":"user","content":"?"}]}`)))
	if !strings.Contains(rec.Body.String(), `"content":"Paris"`) || !strings.Contains(rec.Body.String(), `"done":true`) {
		t.Fatal(rec.Body.String())
	}
	rec = httptest.NewRecorder()
	s.generate(rec, httptest.NewRequest("POST", "/api/generate", strings.NewReader(`{"model":"m","prompt":"?"}`)))
	lines := strings.Split(strings.TrimSpace(rec.Body.String()), "\n")
	if len(lines) != 3 || !strings.Contains(lines[0], `"response":"Par"`) || !strings.Contains(lines[2], `"done":true`) {
		t.Fatal(rec.Body.String())
	}
}

func TestDockerRunArgs(t *testing.T) {
	c := defaultConfig()
	if _, _, err := dockerRunArgs(c); err == nil {
		t.Fatal("modèle absent accepté")
	}
	c.ModelPath = filepath.Join("C:", "Modeles", "qwen.gguf")
	c.Mode = "local"
	a, _, err := dockerRunArgs(c)
	if err != nil {
		t.Fatal(err)
	}
	j := strings.Join(a, " ")
	for _, want := range []string{"--gpus all", "DEVICES=CUDA0,MeshLLM0", "127.0.0.1:8080:8080", "MODEL=/models/qwen.gguf", ":/models:ro", "MESHGPU_MODE=local"} {
		if !strings.Contains(j, want) {
			t.Fatalf("%q absent de %s", want, j)
		}
	}
	if strings.Contains(j, "--restart") {
		t.Fatal("aucune politique de redémarrage : une panne du nœud doit rester visible")
	}
	c.Mode = "remote"
	if _, _, err := dockerRunArgs(c); err == nil {
		t.Fatal("mode nœud sans secret accepté")
	}
	c.NodeAddr, c.NodePin, c.NodeToken = "10.0.0.5:7443", strings.Repeat("a", 64), "0123456789abcdef-secret"
	a, secret, err := dockerRunArgs(c)
	if err != nil {
		t.Fatal(err)
	}
	if j = strings.Join(a, " "); strings.Contains(j, c.NodeToken) {
		t.Fatal("le secret du tunnel ne doit pas figurer sur la ligne de commande docker")
	}
	if len(secret) != 1 || secret[0] != "MESHGPU_TUNNEL_TOKEN="+c.NodeToken {
		t.Fatalf("secret attendu dans le fichier d'environnement : %v", secret)
	}
	var got []string
	_, _ = withSecretEnv(a, secret, func(x []string) (string, error) { got = x; return "", nil })
	if got[0] != "run" || got[1] != "--env-file" {
		t.Fatalf("--env-file attendu juste après run : %v", got[:3])
	}
}

func TestSummarizeLogs(t *testing.T) {
	logs := `load_tensors: offloaded 30/31 layers to GPU
load_tensors:        CUDA0 model buffer size =  3200.00 MiB
load_tensors:     MeshLLM0 model buffer size =  1450.50 MiB
[meshllm] graph_compute #32: 99 nodes, layers 26..29, input MeshLLM0#ffn_inp-26#0 [576 x 1] 2.2 KiB, output result_output 192.0 KiB, 0.56 ms (remote stage)
prompt eval time =      10.00 ms /     5 tokens (    2.00 ms per token,   500.00 tokens per second)
       eval time =     905.64 ms /    47 tokens (   19.27 ms per token,    51.90 tokens per second)`
	s := summarizeLogs(logs)
	if s.MeshLayers != "26 à 29" || s.MeshMode != "remote stage" || s.Offloaded != "30/31" || s.LastEvalTokS != "51.90" || s.Buffers["MeshLLM0"] != "1450.50 MiB" {
		t.Fatalf("%+v", s)
	}
}

func TestRankPeers(t *testing.T) {
	st := json.RawMessage(`{"peers":[{"id":"a","vram_gb":24,"rtt_ms":80},{"id":"b","vram_gb":24,"rtt_ms":5},{"id":"c","vram_gb":8,"rtt_ms":1}]}`)
	p := rankPeers(st)
	if p[0].ID != "b" || p[1].ID != "c" || p[2].ID != "a" { // 80 ms RTT outweighs 3x VRAM
		t.Fatalf("%+v", p)
	}
}

func TestInspectBackendDLL(t *testing.T) {
	dll := os.Getenv("MESHGPU_TEST_DLL")
	if dll == "" {
		t.Skip("MESHGPU_TEST_DLL non défini")
	}
	i := inspectPE(dll)
	if i.Error != "" || i.Machine != "x86_64" {
		t.Fatalf("%+v", i)
	}
	has := map[string]bool{}
	for _, e := range i.KeyExports {
		has[e] = true
	}
	if !has["ggml_backend_init"] || !has["ggml_backend_score"] {
		t.Fatalf("exports manquants : %+v", i)
	}
	for _, l := range i.ImportDLLs {
		if strings.EqualFold(l, "ggml.dll") {
			t.Fatal("la DLL dépend de ggml.dll (registre) : interdit, ggml-base uniquement")
		}
	}
	t.Logf("%s : %s, %s, imports %v, exports %v", i.File, i.Machine, i.Toolchain, i.ImportDLLs, i.KeyExports)
}

func TestGuard(t *testing.T) {
	h := guard(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok")) }), 7860, "tok", "")
	for _, c := range []struct {
		host, path, tok string
		code            int
	}{{"127.0.0.1:7860", "/api/state", "tok", 200}, {"127.0.0.1:7860", "/api/state", "", 403}, {"evil.example:7860", "/", "", 403}, {"localhost:7860", "/", "", 200}} {
		r := httptest.NewRequest("GET", c.path, nil)
		r.Host = c.host
		r.Header.Set("X-MeshGPU-Token", c.tok)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != c.code {
			t.Fatalf("%+v -> %d", c, w.Code)
		}
	}
}

func TestMergeExecutorPlugin(t *testing.T) {
	cfg := map[string]any{"plugins": []any{map[string]any{"name": "other"}, map[string]any{"name": nodePluginName, "command": "old"}}}
	out := mergeExecutorPlugin(cfg, map[string]any{"name": nodePluginName, "command": "/bin/sh"})["plugins"].([]any)
	if len(out) != 2 || out[1].(map[string]any)["command"] != "/bin/sh" {
		t.Fatalf("merge: %v", out)
	}
	s := nodeBootstrap("https://x/b.tgz", strings.Repeat("a", 64), "tok", 7443, []byte("C\n"), []byte("K\n"))
	if !strings.Contains(s, "sha256sum -c") || !strings.Contains(s, "exec \"$D/node/meshgpu\" node-plugin") {
		t.Fatal("le paquet doit être vérifié puis remplacé par le plugin (exec)")
	}
}
