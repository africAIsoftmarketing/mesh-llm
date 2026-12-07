package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"
	"unicode/utf16"
)

// run executes a command with a timeout and returns combined output (UTF-16 output of wsl.exe is decoded).
func run(timeout time.Duration, name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	hideWindow(cmd)
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	err := cmd.Run()
	if errors.Is(err, exec.ErrNotFound) {
		err = fmt.Errorf("commande « %s » introuvable sur ce PC", name)
		if name == "docker" {
			err = fmt.Errorf("Docker est introuvable : installez Docker Desktop (onglet Prérequis)")
		}
	} else if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		err = fmt.Errorf("« %s » n'a pas répondu dans le délai imparti (%s)", name, timeout)
	}
	return strings.TrimSpace(decodeMaybeUTF16(buf.Bytes())), err
}

func decodeMaybeUTF16(b []byte) string {
	if len(b) >= 4 && b[1] == 0 && b[3] == 0 {
		u := make([]uint16, 0, len(b)/2)
		for i := 0; i+1 < len(b); i += 2 {
			u = append(u, uint16(b[i])|uint16(b[i+1])<<8)
		}
		return strings.ReplaceAll(string(utf16.Decode(u)), "\x00", "")
	}
	return string(b)
}

func lookPath(name string) bool {
	_, err := exec.LookPath(name)
	return err == nil
}
