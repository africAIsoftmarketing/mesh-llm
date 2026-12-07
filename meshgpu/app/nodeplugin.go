package main

// Node side of choice 5.1 (b): "meshgpu node-plugin" is the process mesh-llm launches for the
// "meshgpu-executor" plugin pushed by deploy-node (owner-control apply-config).
//
// mesh-llm v0.80.0 spawns an external plugin, then waits for it to connect to the local socket named
// by MESH_LLM_PLUGIN_ENDPOINT and to answer InitializeRequest; a process that does not is killed
// (kill_on_drop) and restarted (mesh-llm-host-runtime/src/plugin/runtime.rs: configured_child_command,
// await_plugin_connection, validate_initialize_response, supervise). This file speaks the minimal
// part of that protocol (mesh-llm-plugin/proto/plugin.proto, framing in mesh-llm-plugin/src/io.rs:
// u32 little-endian length + protobuf Envelope) and supervises:
//   - ggml-rpc-server (same llama.cpp commit, CUDA) bound to 127.0.0.1 only, weight cache enabled;
//   - the MeshGPU TLS 1.3 tunnel (pinned certificate + session-bound token), the only way in.

import (
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const pluginProtocolVersion = 3 // mesh-llm-plugin/src/lib.rs: PROTOCOL_VERSION

// Envelope payload field numbers (plugin.proto, message Envelope, oneof payload).
const (
	fInitializeRequest  = 10
	fInitializeResponse = 11
	fHealthRequest      = 12
	fHealthResponse     = 13
	fShutdownRequest    = 14
	fShutdownResponse   = 15
	fMeshEvent          = 16
	fRPCRequest         = 17
	fRPCNotification    = 19
	fErrorResponse      = 20
	fChannelMessage     = 21
)

const (
	healthOK        = 1 // HealthResponse.Status.STATUS_OK
	healthUnhealthy = 3 // HealthResponse.Status.STATUS_UNHEALTHY
)

// ------------------------------------------------------------------ minimal protobuf codec

func pbVarint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func pbUint(b []byte, field int, v uint64) []byte {
	if v == 0 {
		return b // proto3: default values are not encoded
	}
	b = pbVarint(b, uint64(field)<<3|0)
	return pbVarint(b, v)
}

func pbBytes(b []byte, field int, v []byte) []byte {
	b = pbVarint(b, uint64(field)<<3|2)
	b = pbVarint(b, uint64(len(v)))
	return append(b, v...)
}

func pbString(b []byte, field int, v string) []byte {
	if v == "" {
		return b
	}
	return pbBytes(b, field, []byte(v))
}

type pbField struct {
	num   int
	wire  int
	u     uint64
	bytes []byte
}

func pbParse(b []byte) ([]pbField, error) {
	var out []pbField
	readVarint := func() (uint64, error) {
		var v uint64
		for shift := uint(0); shift < 64; shift += 7 {
			if len(b) == 0 {
				return 0, io.ErrUnexpectedEOF
			}
			c := b[0]
			b = b[1:]
			v |= uint64(c&0x7f) << shift
			if c < 0x80 {
				return v, nil
			}
		}
		return 0, errors.New("varint trop long")
	}
	for len(b) > 0 {
		key, err := readVarint()
		if err != nil {
			return nil, err
		}
		f := pbField{num: int(key >> 3), wire: int(key & 7)}
		switch f.wire {
		case 0:
			if f.u, err = readVarint(); err != nil {
				return nil, err
			}
		case 1:
			if len(b) < 8 {
				return nil, io.ErrUnexpectedEOF
			}
			f.u, b = binary.LittleEndian.Uint64(b), b[8:]
		case 2:
			n, err := readVarint()
			if err != nil {
				return nil, err
			}
			if uint64(len(b)) < n {
				return nil, io.ErrUnexpectedEOF
			}
			f.bytes, b = b[:n], b[n:]
		case 5:
			if len(b) < 4 {
				return nil, io.ErrUnexpectedEOF
			}
			f.u, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		default:
			return nil, fmt.Errorf("type de champ protobuf %d non pris en charge", f.wire)
		}
		out = append(out, f)
	}
	return out, nil
}

// envelope is the part of plugin.proto's Envelope this plugin needs.
type envelope struct {
	version   uint64
	pluginID  string
	requestID uint64
	payload   int    // oneof field number, 0 if none
	body      []byte // encoded payload message
}

func decodeEnvelope(b []byte) (envelope, error) {
	fs, err := pbParse(b)
	if err != nil {
		return envelope{}, err
	}
	var e envelope
	for _, f := range fs {
		switch {
		case f.num == 1 && f.wire == 0:
			e.version = f.u
		case f.num == 2 && f.wire == 2:
			e.pluginID = string(f.bytes)
		case f.num == 3 && f.wire == 0:
			e.requestID = f.u
		case f.num >= 10 && f.wire == 2:
			e.payload, e.body = f.num, f.bytes
		}
	}
	return e, nil
}

func encodeEnvelope(pluginID string, requestID uint64, payload int, body []byte) []byte {
	b := pbUint(nil, 1, pluginProtocolVersion)
	b = pbString(b, 2, pluginID)
	b = pbUint(b, 3, requestID)
	return pbBytes(b, payload, body) // an empty message is still encoded: it selects the oneof
}

func initializeResponse(pluginID, version string) []byte {
	// server_info_json must deserialize as rmcp::model::ServerConfig (InitializeResult, rmcp 3.4.1):
	// protocolVersion, capabilities and serverInfo{name, version} are required.
	info := fmt.Sprintf(`{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":%q,"version":%q}}`, pluginID, version)
	b := pbString(nil, 1, pluginID)
	b = pbUint(b, 2, pluginProtocolVersion)
	b = pbString(b, 3, version)
	return pbString(b, 4, info)
}

func healthResponse(status uint64, detail string) []byte {
	return pbString(pbUint(nil, 1, status), 2, detail)
}

func errorResponse(code int32, msg string) []byte {
	return pbString(pbUint(nil, 1, uint64(int64(code))), 2, msg) // proto int32: sign-extended varint
}

func writeFrame(w io.Writer, msg []byte) error {
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(msg)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	_, err := w.Write(msg)
	return err
}

func readFrame(r io.Reader) ([]byte, error) {
	var hdr [4]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint32(hdr[:])
	if n > 16<<20 {
		return nil, errors.New("trame de plugin trop grande")
	}
	buf := make([]byte, n)
	_, err := io.ReadFull(r, buf)
	return buf, err
}

// servePluginProtocol answers the host until shutdown or disconnection. health reports the executor state.
func servePluginProtocol(conn io.ReadWriter, pluginID string, health func() (bool, string)) error {
	var wmu sync.Mutex
	send := func(reqID uint64, payload int, body []byte) error {
		wmu.Lock()
		defer wmu.Unlock()
		return writeFrame(conn, encodeEnvelope(pluginID, reqID, payload, body))
	}
	for {
		raw, err := readFrame(conn)
		if err != nil {
			return err
		}
		e, err := decodeEnvelope(raw)
		if err != nil {
			return fmt.Errorf("enveloppe illisible : %w", err)
		}
		switch e.payload {
		case fInitializeRequest:
			log.Printf("[node-plugin] initialize (protocole hôte %d)", e.version)
			if err := send(e.requestID, fInitializeResponse, initializeResponse(pluginID, version)); err != nil {
				return err
			}
		case fHealthRequest:
			ok, detail := health()
			st := uint64(healthOK)
			if !ok {
				st = healthUnhealthy
				log.Printf("[node-plugin] santé : %s", detail)
			}
			if err := send(e.requestID, fHealthResponse, healthResponse(st, detail)); err != nil {
				return err
			}
		case fShutdownRequest:
			_ = send(e.requestID, fShutdownResponse, nil)
			return nil
		case fMeshEvent, fRPCNotification, fChannelMessage, 0:
			// notifications: nothing to do
		default:
			if e.requestID != 0 {
				if err := send(e.requestID, fErrorResponse, errorResponse(-32601, "meshgpu-executor: requête non prise en charge")); err != nil {
					return err
				}
			}
		}
	}
}

// ------------------------------------------------------------------ executor supervision

type executor struct {
	dir, rpcHost string
	rpcPort      int
	cache        string
	cmd          *exec.Cmd
	alive        atomic.Bool
	tunnelUp     atomic.Bool
	tunnelErr    atomic.Value
}

func (x *executor) startRPC() error {
	bin := filepath.Join(x.dir, "ggml-rpc-server")
	logf, err := os.OpenFile(filepath.Join(filepath.Dir(x.dir), "executor.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	// loopback only: the tunnel is the single, authenticated entry point
	cmd := exec.Command(bin, "-H", x.rpcHost, "-p", fmt.Sprint(x.rpcPort), "-c")
	cmd.Dir = x.dir
	// the executor is the node's real GPU: never let it load an out-of-tree backend (MeshLLM0 itself)
	env := []string{"LD_LIBRARY_PATH=" + x.dir, "LLAMA_CACHE=" + x.cache}
	for _, e := range os.Environ() {
		if !strings.HasPrefix(e, "GGML_BACKEND_PATH=") && !strings.HasPrefix(e, "LD_LIBRARY_PATH=") &&
			!strings.HasPrefix(e, "LLAMA_CACHE=") && !strings.HasPrefix(e, "MESHLLM_") {
			env = append(env, e)
		}
	}
	cmd.Env = env
	cmd.Stdout, cmd.Stderr = logf, logf
	childDiesWithParent(cmd)
	if err := cmd.Start(); err != nil {
		logf.Close()
		return fmt.Errorf("lancement de %s : %w", bin, err)
	}
	x.cmd = cmd
	x.alive.Store(true)
	log.Printf("[node-plugin] ggml-rpc-server PID %d sur %s:%d (cache %s)", cmd.Process.Pid, x.rpcHost, x.rpcPort, x.cache)
	go func() {
		err := cmd.Wait()
		x.alive.Store(false)
		logf.Close()
		log.Printf("[node-plugin] ggml-rpc-server PID %d arrêté : %v", cmd.Process.Pid, err)
	}()
	return nil
}

// stop terminates the executor by PID (never by name).
func (x *executor) stop() {
	if x.cmd == nil || x.cmd.Process == nil || !x.alive.Load() {
		return
	}
	_ = x.cmd.Process.Signal(syscall.SIGTERM)
	for i := 0; i < 50 && x.alive.Load(); i++ {
		time.Sleep(100 * time.Millisecond)
	}
	if x.alive.Load() {
		_ = x.cmd.Process.Kill()
	}
}

func (x *executor) health() (bool, string) {
	switch {
	case !x.alive.Load():
		return false, "ggml-rpc-server arrêté"
	case !x.tunnelUp.Load():
		msg := "tunnel non démarré"
		if e, ok := x.tunnelErr.Load().(string); ok {
			msg = "tunnel : " + e
		}
		return false, msg
	}
	c, err := net.DialTimeout("tcp", fmt.Sprintf("%s:%d", x.rpcHost, x.rpcPort), 2*time.Second)
	if err != nil {
		return false, "ggml-rpc-server ne répond pas : " + err.Error()
	}
	c.Close()
	return true, "exécuteur et tunnel actifs"
}

func runNodePlugin(args []string) error {
	fs := flag.NewFlagSet("node-plugin", flag.ExitOnError)
	dir := fs.String("dir", "", "dossier du paquet de l'exécuteur (contient ggml-rpc-server)")
	listen := fs.String("listen", "0.0.0.0:7443", "adresse TLS du tunnel")
	rpcPort := fs.Int("rpc-port", 50052, "port local (127.0.0.1) de ggml-rpc-server")
	tokenFile := fs.String("token-file", "", "secret partagé du tunnel")
	certDir := fs.String("cert-dir", "", "dossier du certificat du nœud (node.crt/node.key)")
	cache := fs.String("cache", "", "cache des poids par empreinte (LLAMA_CACHE)")
	_ = fs.Parse(args)
	if *dir == "" {
		self, _ := os.Executable()
		*dir = filepath.Dir(self)
	}
	base := filepath.Dir(*dir)
	if *certDir == "" {
		*certDir = filepath.Join(base, "tls")
	}
	if *cache == "" {
		*cache = filepath.Join(base, "cache")
	}
	if *tokenFile == "" {
		*tokenFile = filepath.Join(base, "token")
	}
	tb, err := os.ReadFile(*tokenFile)
	if err != nil {
		return fmt.Errorf("secret du tunnel : %w", err)
	}
	secret := strings.TrimSpace(string(tb))
	if len(secret) < 16 {
		return errors.New("secret du tunnel trop court (16 caractères minimum)")
	}
	_ = os.MkdirAll(*cache, 0o700)

	x := &executor{dir: *dir, rpcHost: "127.0.0.1", rpcPort: *rpcPort, cache: *cache}
	if err := x.startRPC(); err != nil {
		return err
	}
	defer x.stop()
	forward := fmt.Sprintf("127.0.0.1:%d", *rpcPort)
	ln, err := tunnelListen(*listen, forward, *certDir)
	if err != nil {
		x.tunnelErr.Store(err.Error())
		log.Printf("[node-plugin] tunnel : %v", err)
	} else {
		x.tunnelUp.Store(true)
		go func() {
			err := tunnelServeOn(ln, forward, secret)
			x.tunnelUp.Store(false)
			x.tunnelErr.Store(fmt.Sprint(err))
		}()
		defer ln.Close()
	}

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	endpoint := os.Getenv("MESH_LLM_PLUGIN_ENDPOINT")
	if endpoint == "" {
		log.Printf("[node-plugin] MESH_LLM_PLUGIN_ENDPOINT absent : exécution autonome (Ctrl+C pour arrêter)")
		<-sig
		logTunnelTotals("serve")
		return nil
	}
	transport := os.Getenv("MESH_LLM_PLUGIN_TRANSPORT")
	if transport != "" && transport != "unix" {
		return fmt.Errorf("transport de plugin %q non pris en charge (nœud Linux attendu)", transport)
	}
	conn, err := net.Dial("unix", endpoint)
	if err != nil {
		return fmt.Errorf("connexion à mesh-llm (%s) : %w", endpoint, err)
	}
	defer conn.Close()
	name := os.Getenv("MESH_LLM_PLUGIN_NAME")
	if name == "" {
		name = nodePluginName
	}
	log.Printf("[node-plugin] connecté à mesh-llm (%s), plugin %q", endpoint, name)
	done := make(chan error, 1)
	go func() { done <- servePluginProtocol(conn, name, x.health) }()
	select {
	case err = <-done:
		if err != nil && !errors.Is(err, io.EOF) {
			log.Printf("[node-plugin] fin du protocole : %v", err)
		}
	case <-sig:
	}
	logTunnelTotals("serve")
	log.Printf("[node-plugin] arrêt de l'exécuteur")
	return nil
}
