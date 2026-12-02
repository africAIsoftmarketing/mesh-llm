package main

// Minimal Ollama-compatible API in front of llama-server's OpenAI API.

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"log"
	"net/http"
	"strings"
	"time"
)

type ollamaShim struct{ upstream string }

func runOllama(args []string) error {
	fs := flag.NewFlagSet("ollama", flag.ExitOnError)
	listen := fs.String("listen", ":11434", "adresse d'écoute")
	upstream := fs.String("upstream", "http://127.0.0.1:8080", "API OpenAI de llama-server")
	_ = fs.Parse(args)
	s := &ollamaShim{upstream: strings.TrimRight(*upstream, "/")}
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("Ollama is running")) })
	mux.HandleFunc("/api/version", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]string{"version": "0.5.0-meshgpu"})
	})
	mux.HandleFunc("/api/tags", s.tags)
	mux.HandleFunc("/api/chat", s.chat)
	mux.HandleFunc("/api/generate", s.generate)
	log.Printf("[ollama] API compatible Ollama sur %s -> %s", *listen, s.upstream)
	return http.ListenAndServe(*listen, mux)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func (s *ollamaShim) tags(w http.ResponseWriter, _ *http.Request) {
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	resp, err := http.Get(s.upstream + "/v1/models")
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	_ = json.NewDecoder(resp.Body).Decode(&models)
	out := []map[string]any{}
	for _, m := range models.Data {
		out = append(out, map[string]any{"name": m.ID, "model": m.ID, "modified_at": time.Now().Format(time.RFC3339),
			"details": map[string]string{"format": "gguf"}})
	}
	writeJSON(w, map[string]any{"models": out})
}

type ollamaReq struct {
	Model    string           `json:"model"`
	Messages []map[string]any `json:"messages"`
	Prompt   string           `json:"prompt"`
	Stream   *bool            `json:"stream"`
	Options  map[string]any   `json:"options"`
}

func (s *ollamaShim) chat(w http.ResponseWriter, r *http.Request)     { s.forward(w, r, true) }
func (s *ollamaShim) generate(w http.ResponseWriter, r *http.Request) { s.forward(w, r, false) }

func (s *ollamaShim) forward(w http.ResponseWriter, r *http.Request, chat bool) {
	var in ollamaReq
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	stream := in.Stream == nil || *in.Stream
	msgs := in.Messages
	if !chat {
		msgs = []map[string]any{{"role": "user", "content": in.Prompt}}
	}
	body := map[string]any{"model": in.Model, "messages": msgs, "stream": stream}
	for k, v := range in.Options {
		switch k {
		case "temperature", "top_p", "top_k", "seed", "stop":
			body[k] = v
		case "num_predict":
			body["max_tokens"] = v
		}
	}
	b, _ := json.Marshal(body)
	resp, err := http.Post(s.upstream+"/v1/chat/completions", "application/json", bytes.NewReader(b))
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	emit := func(content string, done bool) map[string]any {
		m := map[string]any{"model": in.Model, "created_at": time.Now().Format(time.RFC3339Nano), "done": done}
		if chat {
			m["message"] = map[string]string{"role": "assistant", "content": content}
		} else {
			m["response"] = content
		}
		return m
	}
	if !stream {
		var out struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&out)
		text := ""
		if len(out.Choices) > 0 {
			text = out.Choices[0].Message.Content
		}
		writeJSON(w, emit(text, true))
		return
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	fl, _ := w.(http.Flusher)
	enc := json.NewEncoder(w)
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var ch struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(data), &ch) == nil && len(ch.Choices) > 0 && ch.Choices[0].Delta.Content != "" {
			_ = enc.Encode(emit(ch.Choices[0].Delta.Content, false))
			if fl != nil {
				fl.Flush()
			}
		}
	}
	_ = enc.Encode(emit("", true))
}
