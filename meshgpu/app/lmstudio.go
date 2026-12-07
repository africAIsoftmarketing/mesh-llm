package main

// LM Studio runtime diagnostics (track B): inspects the PE files of the llama.cpp runtime
// to tell whether GGML_BACKEND_PATH can be honoured and whether a backend DLL is loadable.

import (
	"bytes"
	"debug/pe"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type PEInfo struct {
	File        string   `json:"file"`
	Machine     string   `json:"machine"`
	Toolchain   string   `json:"toolchain"`
	ImportDLLs  []string `json:"import_dlls"`
	Exports     int      `json:"exports"`
	KeyExports  []string `json:"key_exports,omitempty"`
	KeyImports  []string `json:"key_imports,omitempty"`
	MentionsEnv bool     `json:"mentions_ggml_backend_path"`
	Error       string   `json:"error,omitempty"`
}

type RuntimeDiag struct {
	Dir         string          `json:"dir"`
	DisplayData json.RawMessage `json:"display_data,omitempty"`
	Files       []PEInfo        `json:"files"`
	Findings    []string        `json:"findings"`
}

func lmstudioBackendsDir() string {
	h, _ := os.UserHomeDir()
	return filepath.Join(h, ".lmstudio", "extensions", "backends")
}

func findRuntimes() []string {
	m, _ := filepath.Glob(filepath.Join(lmstudioBackendsDir(), "llama.cpp-win-*"))
	h, _ := os.UserHomeDir()
	old, _ := filepath.Glob(filepath.Join(h, ".cache", "lm-studio", "extensions", "backends", "llama.cpp-win-*"))
	m = append(m, old...)
	sort.Strings(m)
	return m
}

var keySyms = []string{"ggml_backend_load_all", "ggml_backend_load_all_from_path", "ggml_backend_load",
	"ggml_backend_register", "ggml_backend_init", "ggml_backend_score", "ggml_backend_reg_count"}

func inspectPE(path string) PEInfo {
	info := PEInfo{File: filepath.Base(path)}
	raw, err := os.ReadFile(path)
	if err != nil {
		info.Error = err.Error()
		return info
	}
	f, err := pe.NewFile(bytes.NewReader(raw))
	if err != nil {
		info.Error = err.Error()
		return info
	}
	defer f.Close()
	switch f.Machine {
	case pe.IMAGE_FILE_MACHINE_AMD64:
		info.Machine = "x86_64"
	case pe.IMAGE_FILE_MACHINE_ARM64:
		info.Machine = "arm64"
	default:
		info.Machine = fmt.Sprintf("0x%x", f.Machine)
	}
	// debug/pe's ImportedLibraries is not implemented: derive DLL names from "symbol:dll" entries
	syms, _ := f.ImportedSymbols()
	seen := map[string]bool{}
	var libs []string
	for _, s := range syms {
		parts := strings.SplitN(s, ":", 2)
		if len(parts) == 2 && !seen[strings.ToLower(parts[1])] {
			seen[strings.ToLower(parts[1])] = true
			libs = append(libs, parts[1])
		}
	}
	info.ImportDLLs = libs
	for _, s := range syms {
		name := strings.SplitN(s, ":", 2)[0]
		for _, k := range keySyms {
			if name == k {
				info.KeyImports = append(info.KeyImports, s)
			}
		}
	}
	exps := peExports(f, raw)
	info.Exports = len(exps)
	for _, e := range exps {
		for _, k := range keySyms {
			if e == k {
				info.KeyExports = append(info.KeyExports, e)
			}
		}
	}
	info.MentionsEnv = bytes.Contains(raw, []byte("GGML_BACKEND_PATH"))
	info.Toolchain = "MSVC"
	for _, l := range libs {
		ll := strings.ToLower(l)
		if strings.HasPrefix(ll, "libgcc") || strings.HasPrefix(ll, "libwinpthread") || strings.HasPrefix(ll, "libstdc++") || ll == "msvcrt.dll" {
			info.Toolchain = "MinGW"
		}
	}
	if bytes.Contains(raw, []byte("GCC: (GNU)")) || bytes.Contains(raw, []byte("Mingw-w64")) {
		info.Toolchain = "MinGW"
	}
	return info
}

// peExports parses the export directory (debug/pe does not expose it).
func peExports(f *pe.File, raw []byte) []string {
	var dirVA, dirSize uint32
	switch oh := f.OptionalHeader.(type) {
	case *pe.OptionalHeader64:
		if oh.NumberOfRvaAndSizes > 0 {
			dirVA, dirSize = oh.DataDirectory[0].VirtualAddress, oh.DataDirectory[0].Size
		}
	case *pe.OptionalHeader32:
		if oh.NumberOfRvaAndSizes > 0 {
			dirVA, dirSize = oh.DataDirectory[0].VirtualAddress, oh.DataDirectory[0].Size
		}
	}
	if dirVA == 0 || dirSize == 0 {
		return nil
	}
	off := func(rva uint32) int {
		for _, s := range f.Sections {
			if rva >= s.VirtualAddress && rva < s.VirtualAddress+s.VirtualSize {
				return int(rva - s.VirtualAddress + s.Offset)
			}
		}
		return -1
	}
	d := off(dirVA)
	if d < 0 || d+40 > len(raw) {
		return nil
	}
	n := binary.LittleEndian.Uint32(raw[d+24:])
	names := off(binary.LittleEndian.Uint32(raw[d+32:]))
	var out []string
	for i := 0; names >= 0 && i < int(n) && names+4*i+4 <= len(raw); i++ {
		p := off(binary.LittleEndian.Uint32(raw[names+4*i:]))
		if p < 0 {
			continue
		}
		e := bytes.IndexByte(raw[p:], 0)
		if e > 0 {
			out = append(out, string(raw[p:p+e]))
		}
	}
	return out
}

func diagnoseRuntime(dir string, extra []string) RuntimeDiag {
	d := RuntimeDiag{Dir: dir}
	if b, err := os.ReadFile(filepath.Join(dir, "display-data.json")); err == nil && json.Valid(b) {
		d.DisplayData = b
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.dll"))
	exe, _ := filepath.Glob(filepath.Join(dir, "*.exe"))
	files = append(append(files, exe...), extra...)
	byName := map[string]PEInfo{}
	for _, p := range files {
		i := inspectPE(p)
		d.Files = append(d.Files, i)
		byName[strings.ToLower(i.File)] = i
	}
	base, hasBase := byName["ggml-base.dll"]
	if hasBase {
		hasLoad := false
		for _, e := range base.KeyExports {
			if e == "ggml_backend_load" {
				hasLoad = true
			}
		}
		d.Findings = append(d.Findings, fmt.Sprintf("ggml-base.dll (%s) exporte %d symboles ; ggml_backend_load présent : %v ; chaîne GGML_BACKEND_PATH : %v",
			base.Toolchain, base.Exports, hasLoad, base.MentionsEnv))
	} else {
		d.Findings = append(d.Findings, "ggml-base.dll absent : ce dossier n'est pas un runtime llama.cpp de LM Studio")
	}
	if reg, ok := byName["ggml_llamacpp.dll"]; ok && len(reg.KeyExports) > 0 {
		static := false
		for _, l := range reg.ImportDLLs {
			if strings.EqualFold(l, "ggml-cpu.dll") || strings.EqualFold(l, "ggml-cuda.dll") {
				static = true
			}
		}
		if static {
			d.Findings = append(d.Findings, "ggml_llamacpp.dll = registre ggml (ggml.dll renommé), CPU/CUDA liés statiquement : llama.dll n'appelle ggml_backend_load_all que si aucun backend n'est enregistré, donc LM Studio IGNORE GGML_BACKEND_PATH ; llama-server.exe l'honore. Le shim MeshGPU (ggml_llamacpp.dll de remplacement) est nécessaire.")
		}
	}
	if _, ok := byName["ggml_llamacpp_orig.dll"]; ok {
		d.Findings = append(d.Findings, "shim MeshGPU installé (ggml_llamacpp_orig.dll présent)")
	}
	if cpu, ok := byName["ggml-cpu.dll"]; ok {
		d.Findings = append(d.Findings, fmt.Sprintf("ggml-cpu.dll exporte ggml_backend_init : %v (sinon MeshLLM0 utilise ggml_backend_cpu_reg)", contains(cpu.KeyExports, "ggml_backend_init")))
	}
	for _, n := range []string{"llm_engine.dll", "llama.dll", "llama-common.dll", "llama-server.exe"} {
		i, ok := byName[n]
		if !ok {
			continue
		}
		calls := "n'importe pas ggml_backend_load_all"
		for _, s := range i.KeyImports {
			if strings.HasPrefix(s, "ggml_backend_load_all") {
				calls = "importe " + s
			}
		}
		d.Findings = append(d.Findings, fmt.Sprintf("%s %s ; imports clés : %v", n, calls, i.KeyImports))
	}
	for _, p := range extra {
		i := byName[strings.ToLower(filepath.Base(p))]
		msg := fmt.Sprintf("%s : %s, %s, dépendances %v, exports clés %v", i.File, i.Machine, i.Toolchain, i.ImportDLLs, i.KeyExports)
		for _, l := range i.ImportDLLs {
			if _, err := os.Stat(filepath.Join(dir, l)); err != nil && !isSystemDLL(l) {
				msg += fmt.Sprintf(" ; ATTENTION %s introuvable à côté du runtime (LoadLibrary échouera)", l)
			}
		}
		d.Findings = append(d.Findings, msg)
	}
	return d
}

func isSystemDLL(n string) bool {
	n = strings.ToLower(n)
	if strings.HasPrefix(n, "api-ms-win-") || strings.HasPrefix(n, "ext-ms-") {
		return true
	}
	switch n {
	case "kernel32.dll", "user32.dll", "advapi32.dll", "ntdll.dll", "msvcrt.dll", "ucrtbase.dll", "ws2_32.dll", "shell32.dll", "ole32.dll":
		return true
	}
	_, err := os.Stat(filepath.Join(os.Getenv("SystemRoot"), "System32", n))
	return err == nil
}

func runDiagLMStudio(args []string) error {
	dirs := args
	var extra []string
	if len(dirs) > 1 {
		extra = dirs[1:]
		dirs = dirs[:1]
	}
	if len(dirs) == 0 {
		dirs = findRuntimes()
	}
	if len(dirs) == 0 {
		return fmt.Errorf("aucun runtime LM Studio trouvé dans %s", lmstudioBackendsDir())
	}
	for _, d := range dirs {
		r := diagnoseRuntime(d, extra)
		b, _ := json.MarshalIndent(r, "", "  ")
		fmt.Println(string(b))
	}
	return nil
}

func contains(l []string, v string) bool {
	for _, x := range l {
		if x == v {
			return true
		}
	}
	return false
}
