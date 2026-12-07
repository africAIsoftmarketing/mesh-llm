package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
)

// Config is persisted in %APPDATA%\MeshGPU\config.json (or ~/.config/MeshGPU).
type Config struct {
	Image       string  `json:"image"`
	ModelPath   string  `json:"model_path"`
	Devices     string  `json:"devices"`      // e.g. "CUDA0,MeshLLM0"
	NGL         int     `json:"ngl"`          // -ngl
	TensorSplit string  `json:"tensor_split"` // e.g. "3,1"
	CtxSize     int     `json:"ctx_size"`
	MeshVRAMGB  float64 `json:"mesh_vram_gb"` // VRAM announced by MeshLLM0 (0 = ask stage worker)
	Mode        string  `json:"mode"`         // "remote" (e-GPU, default) or "local" (explicit diagnostic: computes on the PC)
	NodeAddr    string  `json:"node_addr"`    // host:port of the node tunnel endpoint
	NodePin     string  `json:"node_pin"`     // SHA-256 fingerprint of the node tunnel certificate
	NodeToken   string  `json:"node_token"`   // shared secret for the tunnel
	MeshJoin    string  `json:"mesh_join"`    // mesh-llm invite token (private mesh)
	APIPort     int     `json:"api_port"`
	OllamaPort  int     `json:"ollama_port"`
	ConsolePort int     `json:"console_port"`
	UseGPU      bool    `json:"use_gpu"`
	ExtraArgs   string  `json:"extra_args"`
	NativeLM    bool    `json:"native_lmstudio"`    // native injection enabled: MeshGPU.exe keeps a host tunnel open
	NativePort  int     `json:"native_tunnel_port"` // local port of that tunnel (MESHLLM_ENDPOINT for LM Studio)
	MeshNodeID  string  `json:"mesh_node_id"`       // owner-control endpoint of the node (deploy)
}

func defaultConfig() Config {
	return Config{
		Image:       defaultImage,
		Devices:     "CUDA0,MeshLLM0",
		NGL:         99,
		TensorSplit: "",
		CtxSize:     4096,
		MeshVRAMGB:  0,
		Mode:        "remote",
		APIPort:     8080,
		OllamaPort:  11434,
		ConsolePort: 3131,
		UseGPU:      true,
		NativePort:  50060,
	}
}

var cfgMu sync.Mutex

func configDir() string {
	d, err := os.UserConfigDir()
	if err != nil {
		d = "."
	}
	return filepath.Join(d, "MeshGPU")
}

func loadConfig() Config {
	c := defaultConfig()
	b, err := os.ReadFile(filepath.Join(configDir(), "config.json"))
	if err == nil {
		_ = json.Unmarshal(b, &c)
	}
	if c.Image == "" {
		c.Image = defaultImage
	}
	return c
}

func saveConfig(c Config) error {
	cfgMu.Lock()
	defer cfgMu.Unlock()
	if err := os.MkdirAll(configDir(), 0o700); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(c, "", "  ")
	return os.WriteFile(filepath.Join(configDir(), "config.json"), b, 0o600)
}
