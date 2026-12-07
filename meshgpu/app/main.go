// MeshGPU: Windows control application (and container helper) for the MeshLLM0 virtual GPU.
package main

import (
	"fmt"
	"os"
)

var version = "0.2.0"

// defaultImage is set at build time to ghcr.io/<owner>/meshgpu:<version> (build-windows-app.yml).
var defaultImage = "ghcr.io/meshgpu/meshgpu:cuda12-b12600"

func usage() {
	fmt.Fprintf(os.Stderr, `MeshGPU %s

Utilisation :
  meshgpu                      interface locale (http://127.0.0.1:7860)
  meshgpu ui [--port N] [--no-browser]
  meshgpu prereq               vérifie WSL2, Docker Desktop et l'accès GPU NVIDIA
  meshgpu tunnel serve   --listen :7443 --forward 127.0.0.1:50052 --token-file F
  meshgpu tunnel connect --listen 127.0.0.1:50052 --remote HOTE:7443 --token-file F --pin EMPREINTE
  meshgpu ollama --listen :11434 --upstream http://127.0.0.1:8080
  meshgpu deploy-node --endpoint NOEUD [--node-addr HOTE:7443] [--bundle-url URL --sha256 SHA]
                               pousse l'exécuteur MeshGPU sur un nœud propriétaire (owner-control)
  meshgpu node-plugin          côté nœud : plugin mesh-llm (lancé par mesh-llm, pas à la main)
  meshgpu diag-lmstudio [dossier-runtime] [dll...]
  meshgpu payload-check        vérifie que ggml-meshllm.dll est embarquée
  meshgpu version
`, version)
}

func main() {
	args := os.Args[1:]
	cmd := "ui"
	if len(args) > 0 {
		cmd, args = args[0], args[1:]
	}
	var err error
	switch cmd {
	case "ui":
		err = runUI(args)
	case "prereq":
		err = runPrereqCLI()
	case "tunnel":
		err = runTunnel(args)
	case "ollama":
		err = runOllama(args)
	case "forward":
		err = runForward(args)
	case "deploy-node":
		err = runDeployNode(args)
	case "node-plugin":
		err = runNodePlugin(args)
	case "payload-check":
		err = payloadCheck()
	case "diag-lmstudio":
		err = runDiagLMStudio(args)
	case "version", "--version":
		fmt.Println("meshgpu", version)
	case "help", "-h", "--help":
		usage()
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "erreur :", err)
		os.Exit(1)
	}
}
