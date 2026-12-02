package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

type Check struct {
	ID       string `json:"id"`
	Label    string `json:"label"`
	OK       bool   `json:"ok"`
	Optional bool   `json:"optional"`
	Detail   string `json:"detail"`
	Advice   string `json:"advice,omitempty"`
	Fix      string `json:"fix,omitempty"` // label of the automatic fix button, if any
}

const cudaProbeImage = "nvidia/cuda:12.4.1-base-ubuntu22.04"

func runChecks(cfg Config) []Check {
	var out []Check
	if isWindows {
		out = append(out, checkWSL())
	}
	out = append(out, checkDocker()...)
	out = append(out, checkHostGPU())
	if out[len(out)-1].OK && dockerUp() {
		out = append(out, checkDockerGPU())
	}
	if dockerUp() {
		out = append(out, checkImage(cfg.Image))
	}
	return out
}

func checkWSL() Check {
	c := Check{ID: "wsl", Label: "WSL2 (sous-système Linux)"}
	s, err := run(20*time.Second, "wsl.exe", "--status")
	switch {
	case err != nil && !lookPath("wsl.exe"):
		c.Detail = "wsl.exe introuvable"
	case err == nil && regexp.MustCompile(`(?m)[:：]\s*2\s*$`).MatchString(s):
		c.OK, c.Detail = true, firstLine(s)
	default:
		c.Detail = firstLine(s)
	}
	if !c.OK {
		c.Advice = "WSL2 est requis par Docker Desktop. L'installation demande les droits administrateur puis un redémarrage de Windows."
		c.Fix = "Installer WSL2"
	}
	return c
}

func dockerUp() bool {
	_, err := run(15*time.Second, "docker", "version", "--format", "{{.Server.Version}}")
	return err == nil
}

func checkDocker() []Check {
	cli := Check{ID: "docker-cli", Label: "Docker Desktop installé"}
	srv := Check{ID: "docker-engine", Label: "Moteur Docker démarré"}
	if !lookPath("docker") {
		cli.Detail = "commande docker introuvable"
		cli.Advice = "Docker Desktop sera installé via winget (droits administrateur demandés)."
		cli.Fix = "Installer Docker Desktop"
		srv.Detail = "Docker absent"
		return []Check{cli, srv}
	}
	v, _ := run(15*time.Second, "docker", "version", "--format", "{{.Client.Version}}")
	cli.OK, cli.Detail = true, "client "+firstLine(v)
	sv, err := run(15*time.Second, "docker", "version", "--format", "{{.Server.Version}} ({{.Server.Os}}/{{.Server.Arch}})")
	if err != nil {
		srv.Detail = firstLine(sv)
		srv.Advice = "Lancez Docker Desktop et attendez que la baleine devienne fixe."
		if isWindows {
			srv.Fix = "Démarrer Docker Desktop"
		}
	} else {
		srv.OK, srv.Detail = true, "serveur "+sv
		if !strings.Contains(sv, "linux") {
			srv.OK = false
			srv.Advice = "Docker est en mode conteneurs Windows : basculez sur « Linux containers »."
		}
	}
	return []Check{cli, srv}
}

func checkHostGPU() Check {
	c := Check{ID: "nvidia-host", Label: "Carte NVIDIA et pilote (hôte)", Optional: true}
	s, err := run(15*time.Second, "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader")
	if err != nil {
		c.Detail = "nvidia-smi indisponible"
		c.Advice = "Sans pilote NVIDIA, seul MeshLLM0 (et le CPU) seront utilisés. Installez le pilote depuis nvidia.fr."
		return c
	}
	c.OK, c.Detail = true, s
	return c
}

func checkDockerGPU() Check {
	c := Check{ID: "nvidia-docker", Label: "Accès GPU NVIDIA dans Docker (--gpus all)", Optional: true}
	s, err := run(10*time.Minute, "docker", "run", "--rm", "--gpus", "all", cudaProbeImage, "nvidia-smi", "-L")
	if err != nil {
		c.Detail = lastLines(s, 3)
		c.Advice = "Mettez à jour Docker Desktop et le pilote NVIDIA ; vérifiez que le moteur WSL2 est activé dans Docker Desktop (Settings > General)."
		return c
	}
	c.OK, c.Detail = true, s
	return c
}

func checkImage(image string) Check {
	c := Check{ID: "image", Label: "Image MeshGPU " + image}
	if _, err := run(20*time.Second, "docker", "image", "inspect", image); err != nil {
		c.Detail = "image absente localement"
		c.Fix = "Télécharger l'image"
		c.Advice = "L'image (llama.cpp b12600 + CUDA + MeshLLM0) sera téléchargée depuis le registre GHCR."
		return c
	}
	c.OK, c.Detail = true, "présente"
	return c
}

// applyFix runs the automatic remediation for a failed check.
func applyFix(id string, cfg Config) (string, error) {
	switch id {
	case "wsl":
		return run(30*time.Minute, "powershell", "-NoProfile", "-Command",
			"Start-Process wsl.exe -ArgumentList '--install','--no-distribution' -Verb RunAs -Wait")
	case "docker-cli":
		if !lookPath("winget") {
			return "", fmt.Errorf("winget absent : installez Docker Desktop depuis https://www.docker.com/products/docker-desktop/")
		}
		return run(60*time.Minute, "winget", "install", "-e", "--id", "Docker.DockerDesktop",
			"--accept-package-agreements", "--accept-source-agreements")
	case "docker-engine":
		exe := filepath.Join(os.Getenv("ProgramFiles"), "Docker", "Docker", "Docker Desktop.exe")
		if _, err := os.Stat(exe); err != nil {
			return "", fmt.Errorf("Docker Desktop introuvable (%s)", exe)
		}
		_, err := run(5*time.Second, "cmd", "/c", "start", "", exe)
		for i := 0; i < 60 && !dockerUp(); i++ {
			time.Sleep(3 * time.Second)
		}
		if !dockerUp() {
			return "", fmt.Errorf("Docker Desktop ne répond pas encore, réessayez dans une minute")
		}
		return "Docker Desktop démarré", err
	case "image":
		return run(60*time.Minute, "docker", "pull", cfg.Image)
	}
	return "", fmt.Errorf("aucune correction automatique pour %q", id)
}

func runPrereqCLI() error {
	for _, c := range runChecks(loadConfig()) {
		st := "OK "
		if !c.OK {
			st = "KO "
			if c.Optional {
				st = "-- "
			}
		}
		fmt.Printf("[%s] %s : %s\n", st, c.Label, c.Detail)
		if !c.OK && c.Advice != "" {
			fmt.Printf("      -> %s\n", c.Advice)
		}
	}
	return nil
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return strings.TrimSpace(s[:i])
	}
	return s
}

func lastLines(s string, n int) string {
	l := strings.Split(strings.TrimSpace(s), "\n")
	if len(l) > n {
		l = l[len(l)-n:]
	}
	return strings.Join(l, "\n")
}
