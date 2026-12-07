package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const containerName = "meshgpu"

// nodeEnv returns the non-secret and secret environment needed to reach the node (remote mode).
func nodeEnv(c Config) (public, secret []string, err error) {
	public = []string{"MESHGPU_MODE=" + c.Mode, "MESHLLM_VRAM_GB=" + strconv.FormatFloat(c.MeshVRAMGB, 'f', -1, 64)}
	if c.Mode == "remote" {
		if c.NodeAddr == "" || c.NodePin == "" || len(c.NodeToken) < 16 {
			return nil, nil, fmt.Errorf("mode nœud : adresse, empreinte et secret (16 caractères min.) obligatoires — onglet 2, ou « Déployer l'exécuteur » (onglet 4)")
		}
		public = append(public, "NODE_ADDR="+c.NodeAddr, "MESHGPU_TUNNEL_PIN="+c.NodePin)
		secret = append(secret, "MESHGPU_TUNNEL_TOKEN="+c.NodeToken)
	}
	if c.MeshJoin != "" {
		secret = append(secret, "MESH_JOIN="+c.MeshJoin)
	}
	return public, secret, nil
}

// withSecretEnv writes secrets to a private env file used by "docker run --env-file", so they never
// appear on a command line (visible to other processes) nor in the application journal.
func withSecretEnv(args []string, secret []string, run func([]string) (string, error)) (string, error) {
	if len(secret) == 0 {
		return run(args)
	}
	f, err := os.CreateTemp(configDir(), "env-*.list")
	if err != nil {
		if err = os.MkdirAll(configDir(), 0o700); err == nil {
			f, err = os.CreateTemp(configDir(), "env-*.list")
		}
		if err != nil {
			return "", err
		}
	}
	name := f.Name()
	defer os.Remove(name)
	_ = f.Chmod(0o600)
	_, err = f.WriteString(strings.Join(secret, "\n") + "\n")
	f.Close()
	if err != nil {
		return "", err
	}
	// args[0] is "run": the option goes right after it, well before the image name
	full := append([]string{args[0], "--env-file", name}, args[1:]...)
	return run(full)
}

// dockerRunArgs builds the "docker run" command line for the engine container (secrets apart).
// No restart policy: a node failure must surface as a stopped engine, never be retried silently.
func dockerRunArgs(c Config) ([]string, []string, error) {
	if c.ModelPath == "" {
		return nil, nil, fmt.Errorf("aucun modèle GGUF sélectionné")
	}
	pub, secret, err := nodeEnv(c)
	if err != nil {
		return nil, nil, err
	}
	dir, file := filepath.Dir(c.ModelPath), filepath.Base(c.ModelPath)
	a := []string{"run", "-d", "--name", containerName,
		"-p", fmt.Sprintf("127.0.0.1:%d:8080", c.APIPort),
		"-p", fmt.Sprintf("127.0.0.1:%d:11434", c.OllamaPort),
		"-p", fmt.Sprintf("127.0.0.1:%d:3131", c.ConsolePort),
		"-v", dir + ":/models:ro",
		"-e", "MODEL=/models/" + file,
		"-e", "DEVICES=" + c.Devices,
		"-e", "NGL=" + strconv.Itoa(c.NGL),
		"-e", "CTX=" + strconv.Itoa(c.CtxSize),
		"-e", "TENSOR_SPLIT=" + c.TensorSplit,
		"-e", "EXTRA_ARGS=" + c.ExtraArgs,
	}
	for _, e := range pub {
		a = append(a, "-e", e)
	}
	if c.UseGPU {
		a = append(a, "--gpus", "all")
	}
	return append(a, c.Image, "serve"), secret, nil
}

func containerState() string {
	s, err := run(10*time.Second, "docker", "inspect", "-f", "{{.State.Status}}", containerName)
	if err != nil {
		return "absent"
	}
	return s
}

func startContainer(c Config) (string, error) {
	_, _ = run(30*time.Second, "docker", "rm", "-f", containerName)
	args, secret, err := dockerRunArgs(c)
	if err != nil {
		return "", err
	}
	return withSecretEnv(args, secret, func(a []string) (string, error) { return run(10*time.Minute, "docker", a...) })
}

func stopContainer() (string, error) {
	out, err := run(40*time.Second, "docker", "stop", "-t", "15", containerName)
	_, _ = run(20*time.Second, "docker", "rm", "-f", containerName)
	return out, err
}

func containerLogs(n int) string {
	s, _ := run(15*time.Second, "docker", "logs", "--tail", strconv.Itoa(n), containerName)
	return s
}

// listDevices runs "llama-server --list-devices" in an ephemeral container, reaching the node in remote
// mode; an unreachable node is reported (0 MiB + reason) instead of aborting the listing.
func listDevices(c Config) (string, error) {
	pub, secret, err := nodeEnv(c)
	if err != nil {
		return "", err
	}
	a := []string{"run", "--rm", "-e", "MESHLLM_ON_UNREACHABLE=report", "-e", "MESHLLM_CONNECT_TIMEOUT_S=8"}
	for _, e := range pub {
		a = append(a, "-e", e)
	}
	if c.UseGPU {
		a = append(a, "--gpus", "all")
	}
	a = append(a, c.Image, "list-devices")
	return withSecretEnv(a, secret, func(x []string) (string, error) { return run(5*time.Minute, "docker", x...) })
}

// --------------------------------------------------------------- log analysis

var (
	reLayers  = regexp.MustCompile(`graph_compute #(\d+): \d+ nodes, layers (-?\d+)\.\.(-?\d+).*?, ([\d.]+) ms \((local|remote stage)\)`)
	reOffload = regexp.MustCompile(`offloaded (\d+)/(\d+) layers to GPU`)
	reBuf     = regexp.MustCompile(`(\S+) model buffer size =\s+([\d.]+) MiB`)
	reEval    = regexp.MustCompile(`eval time =\s+([\d.]+) ms /\s+(\d+) tokens.*?([\d.]+) tokens per second`)
	reCount   = regexp.MustCompile(`counters \(\w+\): weights offered ([\d.]+) MiB, activations up ([\d.]+) KiB, down ([\d.]+) KiB`)
	reHand    = regexp.MustCompile(`connected to stage worker .*handshake ([\d.]+) ms`)
	reTotal   = regexp.MustCompile(`\[tunnel\] total \w+ : ([\d.]+) MiB envoyés, ([\d.]+) MiB reçus`)
)

type LogSummary struct {
	MeshLayers   string            `json:"mesh_layers"`
	MeshMode     string            `json:"mesh_mode"`
	MeshComputes string            `json:"mesh_computes"`
	MeshLastMs   string            `json:"mesh_last_ms"`
	Offloaded    string            `json:"offloaded"`
	Buffers      map[string]string `json:"buffers"`
	LastEvalTokS string            `json:"last_eval_tok_s"`
	WeightsMiB   string            `json:"weights_offered_mib"`
	ActUpKiB     string            `json:"act_up_kib"`
	ActDownKiB   string            `json:"act_down_kib"`
	HandshakeMs  string            `json:"handshake_ms"`
	TunnelUpMiB  string            `json:"tunnel_up_mib"`
	Fatal        string            `json:"fatal,omitempty"`
	MeshLogLines []string          `json:"mesh_log_lines"`
}

func summarizeLogs(logs string) LogSummary {
	s := LogSummary{Buffers: map[string]string{}}
	sc := bufio.NewScanner(strings.NewReader(logs))
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		l := sc.Text()
		if m := reLayers.FindStringSubmatch(l); m != nil {
			s.MeshComputes, s.MeshLayers, s.MeshLastMs, s.MeshMode = m[1], m[2]+" à "+m[3], m[4], m[5]
		}
		if m := reOffload.FindStringSubmatch(l); m != nil {
			s.Offloaded = m[1] + "/" + m[2]
		}
		if m := reBuf.FindStringSubmatch(l); m != nil {
			s.Buffers[m[1]] = m[2] + " MiB"
		}
		if m := reEval.FindStringSubmatch(l); m != nil && !strings.Contains(l, "prompt") {
			s.LastEvalTokS = m[3]
		}
		if m := reCount.FindStringSubmatch(l); m != nil {
			s.WeightsMiB, s.ActUpKiB, s.ActDownKiB = m[1], m[2], m[3]
		}
		if m := reHand.FindStringSubmatch(l); m != nil {
			s.HandshakeMs = m[1]
		}
		if m := reTotal.FindStringSubmatch(l); m != nil {
			s.TunnelUpMiB = m[1]
		}
		if strings.Contains(l, "[meshllm]") && strings.Contains(l, "FATAL") {
			s.Fatal = l
		}
		if strings.Contains(l, "[meshllm]") || strings.Contains(l, "[tunnel]") {
			s.MeshLogLines = append(s.MeshLogLines, l)
		}
	}
	if len(s.MeshLogLines) > 40 {
		s.MeshLogLines = s.MeshLogLines[len(s.MeshLogLines)-40:]
	}
	return s
}

// --------------------------------------------------------------- engine metrics / test

var httpc = &http.Client{Timeout: 5 * time.Second}

func engineMetrics(c Config) map[string]float64 {
	out := map[string]float64{}
	resp, err := httpc.Get(fmt.Sprintf("http://127.0.0.1:%d/metrics", c.APIPort))
	if err != nil {
		return out
	}
	defer resp.Body.Close()
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		l := sc.Text()
		if strings.HasPrefix(l, "#") || !strings.HasPrefix(l, "llamacpp:") {
			continue
		}
		f := strings.Fields(l)
		if len(f) == 2 {
			if v, err := strconv.ParseFloat(f[1], 64); err == nil {
				out[strings.TrimPrefix(f[0], "llamacpp:")] = v
			}
		}
	}
	return out
}

func engineHealth(c Config) bool {
	resp, err := httpc.Get(fmt.Sprintf("http://127.0.0.1:%d/health", c.APIPort))
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == 200
}

type TestResult struct {
	Text       string  `json:"text"`
	LatencyMs  float64 `json:"latency_ms"`
	TTFTMs     float64 `json:"ttft_ms"`
	TokPerSec  float64 `json:"tok_per_s"`
	Tokens     int     `json:"tokens"`
	PromptTokS float64 `json:"prompt_tok_per_s"`
}

func engineTest(c Config, prompt string) (TestResult, error) {
	body, _ := json.Marshal(map[string]any{
		"model": "meshgpu", "max_tokens": 96, "temperature": 0,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	})
	t0 := time.Now()
	cl := &http.Client{Timeout: 5 * time.Minute}
	resp, err := cl.Post(fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", c.APIPort), "application/json", bytes.NewReader(body))
	if err != nil {
		return TestResult{}, fmt.Errorf("le moteur ne répond pas sur le port %d : démarrez-le ou attendez la fin du chargement du modèle", c.APIPort)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var r struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Timings struct {
			PromptMs           float64 `json:"prompt_ms"`
			PredictedN         int     `json:"predicted_n"`
			PredictedPerSecond float64 `json:"predicted_per_second"`
			PromptPerSecond    float64 `json:"prompt_per_second"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(raw, &r); err != nil || len(r.Choices) == 0 {
		return TestResult{}, fmt.Errorf("réponse inattendue : %.300s", string(raw))
	}
	return TestResult{Text: r.Choices[0].Message.Content, LatencyMs: float64(time.Since(t0).Milliseconds()),
		TTFTMs: r.Timings.PromptMs, TokPerSec: r.Timings.PredictedPerSecond, Tokens: r.Timings.PredictedN,
		PromptTokS: r.Timings.PromptPerSecond}, nil
}

func meshStatus(c Config) (json.RawMessage, error) {
	resp, err := httpc.Get(fmt.Sprintf("http://127.0.0.1:%d/api/status", c.ConsolePort))
	if err != nil {
		return nil, fmt.Errorf("console mesh-llm injoignable sur le port %d (moteur arrêté ou aucun jeton d'invitation)", c.ConsolePort)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil || !json.Valid(b) {
		return nil, fmt.Errorf("réponse non JSON de la console mesh-llm")
	}
	return b, nil
}
