//go:build !windows

package main

import "os/exec"

func hideWindow(cmd *exec.Cmd) {}

const isWindows = false
