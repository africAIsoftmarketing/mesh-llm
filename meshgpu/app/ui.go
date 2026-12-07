package main

import (
	"context"
	"crypto/rand"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed web/*
var webFS embed.FS

//go:embed payload/*
var payloadFS embed.FS

type app struct {
	mu       sync.Mutex
	cfg      Config
	checks   []Check
	checking bool
	journal  []string
	token    string
	quit     chan struct{}
}

func (a *app) logf(format string, v ...any) {
	line := time.Now().Format("15:04:05") + "  " + fmt.Sprintf(format, v...)
	log.Println(line)
	a.mu.Lock()
	a.journal = append(a.journal, line)
	if len(a.journal) > 300 {
		a.journal = a.journal[len(a.journal)-300:]
	}
	a.mu.Unlock()
}

func runUI(args []string) error {
	fl := flag.NewFlagSet("ui", flag.ExitOnError)
	port := fl.Int("port", 7860, "port de l'interface locale")
	noBrowser := fl.Bool("no-browser", false, "ne pas ouvrir le navigateur")
	listenAddr := fl.String("listen", "127.0.0.1", "adresse d'écoute (laisser 127.0.0.1)")
	allowHost := fl.String("allow-host", "", "nom d'hôte supplémentaire autorisé (tests)")
	_ = fl.Parse(args)

	tok := make([]byte, 16)
	_, _ = rand.Read(tok)
	a := &app{cfg: loadConfig(), token: hex.EncodeToString(tok), quit: make(chan struct{})}
	if t := os.Getenv("MESHGPU_UI_TOKEN"); len(t) >= 16 {
		a.token = t
	}
	ln, err := net.Listen("tcp", fmt.Sprintf("%s:%d", *listenAddr, *port))
	if err != nil {
		return fmt.Errorf("port %d occupé (MeshGPU est peut-être déjà ouvert) : %w", *port, err)
	}
	srv := &http.Server{Handler: a.routes(*port, *allowHost)}
	go func() { _ = srv.Serve(ln) }()
	url := fmt.Sprintf("http://127.0.0.1:%d/?t=%s", *port, a.token)
	a.logf("MeshGPU %s prêt sur %s", version, strings.Split(url, "?")[0])
	if !*noBrowser {
		openBrowser(url)
	}
	go a.refreshChecks()

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	select {
	case <-sig:
	case <-a.quit:
	}
	a.shutdown()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	return srv.Shutdown(ctx)
}

// shutdown stops every process started by the application (the engine container and its children).
func (a *app) shutdown() {
	a.logf("arrêt : fermeture du conteneur %s", containerName)
	if st := containerState(); st != "absent" {
		if _, err := stopContainer(); err != nil {
			a.logf("arrêt du conteneur : %v", err)
		}
	}
	a.logf("arrêt terminé")
}

func openBrowser(url string) {
	if isWindows {
		_, _ = run(10*time.Second, "rundll32", "url.dll,FileProtocolHandler", url)
		return
	}
	_, _ = run(10*time.Second, "xdg-open", url)
}

func (a *app) refreshChecks() {
	a.mu.Lock()
	if a.checking {
		a.mu.Unlock()
		return
	}
	a.checking = true
	cfg := a.cfg
	a.mu.Unlock()
	a.logf("vérification des prérequis…")
	c := runChecks(cfg)
	a.mu.Lock()
	a.checks, a.checking = c, false
	a.mu.Unlock()
	a.logf("prérequis vérifiés")
}

func (a *app) routes(port int, extraHost string) http.Handler {
	mux := http.NewServeMux()
	sub, _ := fs.Sub(webFS, "web")
	mux.Handle("/", http.FileServer(http.FS(sub)))
	api := func(path string, h func(r *http.Request) (any, error)) {
		mux.HandleFunc(path, func(w http.ResponseWriter, r *http.Request) {
			v, err := h(r)
			w.Header().Set("Content-Type", "application/json")
			if err != nil {
				w.WriteHeader(http.StatusBadRequest)
				_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
				return
			}
			_ = json.NewEncoder(w).Encode(v)
		})
	}
	api("/api/state", a.apiState)
	api("/api/config", a.apiConfig)
	api("/api/prereq", a.apiPrereq)
	api("/api/prereq/fix", a.apiFix)
	api("/api/pickfile", a.apiPick)
	api("/api/devices", a.apiDevices)
	api("/api/start", a.apiStart)
	api("/api/stop", a.apiStop)
	api("/api/logs", a.apiLogs)
	api("/api/metrics", a.apiMetrics)
	api("/api/test", a.apiTest)
	api("/api/mesh", a.apiMesh)
	api("/api/lmstudio", a.apiLMStudio)
	api("/api/lmstudio/native", a.apiNative)
	api("/api/install", a.apiInstall)
	api("/api/quit", func(r *http.Request) (any, error) {
		go func() { time.Sleep(300 * time.Millisecond); close(a.quit) }()
		return map[string]bool{"ok": true}, nil
	})
	return guard(mux, port, a.token, extraHost)
}

// guard blocks DNS rebinding and cross-site requests: Host must be loopback, API calls carry the session token.
func guard(next http.Handler, port int, token, extraHost string) http.Handler {
	allowed := map[string]bool{fmt.Sprintf("127.0.0.1:%d", port): true, fmt.Sprintf("localhost:%d", port): true}
	if extraHost != "" {
		allowed[extraHost] = true
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !allowed[r.Host] {
			http.Error(w, "hôte refusé : "+r.Host, http.StatusForbidden)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/api/") && r.Header.Get("X-MeshGPU-Token") != token {
			http.Error(w, "jeton de session invalide", http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func decode(r *http.Request, v any) error {
	if r.Method != http.MethodPost {
		return errors.New("POST attendu")
	}
	return json.NewDecoder(r.Body).Decode(v)
}

func (a *app) snapshot() Config {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.cfg
}

func (a *app) apiState(*http.Request) (any, error) {
	cfg := a.snapshot()
	a.mu.Lock()
	j := append([]string(nil), a.journal...)
	checks, checking := a.checks, a.checking
	a.mu.Unlock()
	st := containerState()
	// secrets are write-only: the page only learns whether they are set
	tokenSet, joinSet := cfg.NodeToken != "", cfg.MeshJoin != ""
	cfg.NodeToken, cfg.MeshJoin = "", ""
	return map[string]any{
		"version": version, "config": cfg, "node_token_set": tokenSet, "mesh_join_set": joinSet, "container": st, "engine_ready": st == "running" && engineHealth(cfg),
		"checks": checks, "checking": checking, "journal": j, "windows": isWindows,
		"api_url":    fmt.Sprintf("http://127.0.0.1:%d/v1", cfg.APIPort),
		"ollama_url": fmt.Sprintf("http://127.0.0.1:%d", cfg.OllamaPort),
	}, nil
}

func (a *app) apiConfig(r *http.Request) (any, error) {
	var c Config
	if err := decode(r, &c); err != nil {
		return nil, err
	}
	if c.Mode != "local" && c.Mode != "remote" {
		return nil, errors.New("mode inconnu")
	}
	a.mu.Lock()
	if c.NodeToken == "" {
		c.NodeToken = a.cfg.NodeToken
	}
	if c.MeshJoin == "" {
		c.MeshJoin = a.cfg.MeshJoin
	}
	a.mu.Unlock()
	if c.Mode == "remote" {
		if c.NodeAddr == "" || !strings.Contains(c.NodeAddr, ":") {
			return nil, errors.New("mode nœud : adresse attendue sous la forme hôte:port")
		}
		if p := strings.ReplaceAll(c.NodePin, ":", ""); len(p) != 64 {
			return nil, errors.New("mode nœud : l'empreinte du certificat doit compter 64 caractères hexadécimaux")
		}
		if len(c.NodeToken) < 16 {
			return nil, errors.New("mode nœud : le secret partagé doit compter au moins 16 caractères")
		}
	}
	a.mu.Lock()
	a.cfg = c
	a.mu.Unlock()
	if err := saveConfig(c); err != nil {
		return nil, err
	}
	a.logf("configuration enregistrée (périphériques %s, -ngl %d, mode %s)", c.Devices, c.NGL, c.Mode)
	c.NodeToken, c.MeshJoin = "", ""
	return c, nil
}

func (a *app) apiPrereq(*http.Request) (any, error) {
	go a.refreshChecks()
	return map[string]bool{"started": true}, nil
}

func (a *app) apiFix(r *http.Request) (any, error) {
	var in struct{ ID string }
	if err := decode(r, &in); err != nil {
		return nil, err
	}
	a.logf("correction automatique : %s", in.ID)
	out, err := applyFix(in.ID, a.snapshot())
	if err != nil {
		a.logf("échec : %v %s", err, lastLines(out, 2))
		return nil, fmt.Errorf("%v %s", err, lastLines(out, 2))
	}
	a.logf("terminé : %s", lastLines(out, 1))
	go a.refreshChecks()
	return map[string]string{"output": lastLines(out, 5)}, nil
}

func (a *app) apiPick(*http.Request) (any, error) {
	if !isWindows {
		return nil, errors.New("sélecteur de fichiers disponible sous Windows uniquement : saisissez le chemin")
	}
	ps := `Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; ` +
		`$d.Filter = 'Modèles GGUF (*.gguf)|*.gguf'; $d.Title = 'Choisir un modèle GGUF'; ` +
		`$f = New-Object System.Windows.Forms.Form; $f.TopMost = $true; ` +
		`if ($d.ShowDialog($f) -eq 'OK') { [Console]::OutputEncoding = [Text.Encoding]::UTF8; $d.FileName }`
	out, err := run(10*time.Minute, "powershell", "-NoProfile", "-STA", "-Command", ps)
	if err != nil {
		return nil, fmt.Errorf("sélecteur : %v", err)
	}
	return map[string]string{"path": strings.TrimSpace(out)}, nil
}

func (a *app) apiDevices(*http.Request) (any, error) {
	host := checkHostGPU()
	out, err := listDevices(a.snapshot())
	res := map[string]any{"host": host.Detail, "engine": out}
	if err != nil {
		res["engine_error"] = err.Error()
	}
	return res, nil
}

func (a *app) apiStart(*http.Request) (any, error) {
	cfg := a.snapshot()
	a.logf("démarrage du moteur : %s sur %s", filepath.Base(cfg.ModelPath), cfg.Devices)
	out, err := startContainer(cfg)
	if err != nil {
		a.logf("échec du démarrage : %v %s", err, lastLines(out, 2))
		return nil, fmt.Errorf("%v %s", err, lastLines(out, 3))
	}
	a.logf("conteneur démarré (%s)", firstLine(out)[:min(12, len(firstLine(out)))])
	return map[string]string{"id": firstLine(out)}, nil
}

func (a *app) apiStop(*http.Request) (any, error) {
	a.logf("arrêt du moteur")
	_, err := stopContainer()
	return map[string]bool{"ok": err == nil}, nil
}

func (a *app) apiLogs(*http.Request) (any, error) {
	l := containerLogs(400)
	return map[string]any{"logs": lastLines(l, 200), "summary": summarizeLogs(l)}, nil
}

func (a *app) apiMetrics(*http.Request) (any, error) { return engineMetrics(a.snapshot()), nil }

func (a *app) apiTest(r *http.Request) (any, error) {
	var in struct{ Prompt string }
	if err := decode(r, &in); err != nil {
		return nil, err
	}
	if in.Prompt == "" {
		in.Prompt = "Présente-toi en deux phrases."
	}
	res, err := engineTest(a.snapshot(), in.Prompt)
	if err == nil {
		a.logf("test : %d tokens, %.1f tokens/s, latence %.0f ms", res.Tokens, res.TokPerSec, res.LatencyMs)
	}
	return res, err
}

func (a *app) apiMesh(*http.Request) (any, error) {
	st, err := meshStatus(a.snapshot())
	if err != nil {
		return map[string]any{"reachable": false, "error": err.Error()}, nil
	}
	return map[string]any{"reachable": true, "status": st, "ranked_peers": rankPeers(st)}, nil
}

func (a *app) apiLMStudio(*http.Request) (any, error) {
	dirs := findRuntimes()
	var diags []RuntimeDiag
	dll := installedDLL()
	for _, d := range dirs {
		var extra []string
		if _, err := os.Stat(dll); err == nil {
			extra = []string{dll}
		}
		diags = append(diags, diagnoseRuntime(d, extra))
	}
	return map[string]any{"backends_dir": lmstudioBackendsDir(), "runtimes": diags,
		"native_enabled": os.Getenv("GGML_BACKEND_PATH") != "", "dll": dll}, nil
}

func installDir() string {
	d := os.Getenv("LOCALAPPDATA")
	if d == "" {
		d = configDir()
	}
	return filepath.Join(d, "MeshGPU")
}

func installedDLL() string { return filepath.Join(installDir(), "ggml-meshllm.dll") }

// apiNative enables/disables native injection into LM Studio: user environment variables plus the
// registry shim (LM Studio's engine never calls ggml_backend_load_all, so GGML_BACKEND_PATH alone is ignored).
func (a *app) apiNative(r *http.Request) (any, error) {
	var in struct{ Enable bool }
	if err := decode(r, &in); err != nil {
		return nil, err
	}
	if !isWindows {
		return nil, errors.New("injection native : Windows uniquement")
	}
	cfg := a.snapshot()
	var done []string
	if in.Enable {
		if err := extractPayload(); err != nil {
			return nil, err
		}
		for k, v := range map[string]string{"GGML_BACKEND_PATH": installedDLL(), "MESHLLM_VRAM_GB": fmt.Sprint(cfg.MeshVRAMGB), "MESHLLM_LOG": "1"} {
			if out, err := run(20*time.Second, "setx", k, v); err != nil {
				return nil, fmt.Errorf("setx %s : %v %s", k, err, out)
			}
		}
		shim := filepath.Join(installDir(), "ggml_llamacpp_shim.dll")
		for _, rt := range findRuntimes() {
			reg, orig := filepath.Join(rt, "ggml_llamacpp.dll"), filepath.Join(rt, "ggml_llamacpp_orig.dll")
			if _, err := os.Stat(shim); err != nil {
				break
			}
			if _, err := os.Stat(orig); err != nil {
				if err := os.Rename(reg, orig); err != nil {
					return nil, fmt.Errorf("%s : %v (fermez LM Studio)", rt, err)
				}
			}
			b, _ := os.ReadFile(shim)
			if err := os.WriteFile(reg, b, 0o644); err != nil {
				return nil, err
			}
			done = append(done, filepath.Base(rt))
		}
		a.logf("injection native activée (%d runtime(s) adaptés) : redémarrez LM Studio", len(done))
	} else {
		for _, k := range []string{"GGML_BACKEND_PATH", "MESHLLM_VRAM_GB", "MESHLLM_LOG"} {
			_, _ = run(20*time.Second, "reg", "delete", `HKCU\Environment`, "/v", k, "/f")
		}
		for _, rt := range findRuntimes() {
			orig := filepath.Join(rt, "ggml_llamacpp_orig.dll")
			if _, err := os.Stat(orig); err == nil {
				if err := os.Rename(orig, filepath.Join(rt, "ggml_llamacpp.dll")); err != nil {
					return nil, fmt.Errorf("%s : %v (fermez LM Studio)", rt, err)
				}
				done = append(done, filepath.Base(rt))
			}
		}
		a.logf("injection native désactivée (%d runtime(s) restaurés) : redémarrez LM Studio", len(done))
	}
	return map[string]any{"enabled": in.Enable, "runtimes": done}, nil
}

func extractPayload() error {
	entries, _ := payloadFS.ReadDir("payload")
	n := 0
	if err := os.MkdirAll(installDir(), 0o755); err != nil {
		return err
	}
	// ggml-meshllm.dll and the ggml-rpc.dll it needs for the remote stage (same llama.cpp commit as LM Studio)
	for _, e := range entries {
		if !strings.HasSuffix(strings.ToLower(e.Name()), ".dll") {
			continue
		}
		b, err := payloadFS.ReadFile("payload/" + e.Name())
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(installDir(), e.Name()), b, 0o644); err != nil {
			return err
		}
		n++
	}
	if _, err := payloadFS.ReadFile("payload/ggml-meshllm.dll"); err != nil || n == 0 {
		return errors.New("ggml-meshllm.dll n'est pas embarquée dans ce binaire (construction sans piste B)")
	}
	return nil
}

// apiInstall copies the executable to %LOCALAPPDATA%\MeshGPU and creates Start menu / desktop shortcuts.
func (a *app) apiInstall(*http.Request) (any, error) {
	if !isWindows {
		return nil, errors.New("installation : Windows uniquement")
	}
	self, err := os.Executable()
	if err != nil {
		return nil, err
	}
	dst := filepath.Join(installDir(), "MeshGPU.exe")
	if err := os.MkdirAll(installDir(), 0o755); err != nil {
		return nil, err
	}
	if !strings.EqualFold(self, dst) {
		b, err := os.ReadFile(self)
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(dst, b, 0o755); err != nil {
			return nil, err
		}
	}
	_ = extractPayload()
	ps := fmt.Sprintf(`$s = New-Object -ComObject WScript.Shell; foreach ($p in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) { $l = $s.CreateShortcut((Join-Path $p 'MeshGPU.lnk')); $l.TargetPath = '%s'; $l.WorkingDirectory = '%s'; $l.Description = 'MeshGPU - GPU virtuel mesh-llm'; $l.Save() }`, dst, installDir())
	if out, err := run(30*time.Second, "powershell", "-NoProfile", "-Command", ps); err != nil {
		return nil, fmt.Errorf("raccourcis : %v %s", err, out)
	}
	a.logf("installé dans %s (raccourcis menu Démarrer et Bureau)", installDir())
	return map[string]string{"path": dst}, nil
}
