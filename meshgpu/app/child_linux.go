//go:build linux

package main

import (
	"os/exec"
	"syscall"
)

// childDiesWithParent makes the kernel stop the executor if the plugin process disappears
// (mesh-llm kills its plugin with SIGKILL on restart: no orphan ggml-rpc-server is left behind).
func childDiesWithParent(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGTERM}
}
