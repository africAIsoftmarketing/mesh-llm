package main

// Encrypted, authenticated TCP tunnel (TLS 1.3, pinned server certificate + shared token).
// Used to carry stage traffic between the PC container and the node: the stage
// transport must never be exposed in clear text on a network.

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math/big"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

type counters struct{ up, down atomic.Int64 }

// totals over every session of this tunnel process: printed periodically and when it stops,
// so a test can read the bytes really sent (weights not re-sent thanks to the node cache).
var tunnelTotals counters

func logTunnelTotals(tag string) {
	log.Printf("[tunnel] total %s : %.2f MiB envoyés, %.2f MiB reçus", tag,
		float64(tunnelTotals.up.Load())/1048576, float64(tunnelTotals.down.Load())/1048576)
}

// printTotalsOnExit logs the totals on SIGTERM/SIGINT, then exits.
func printTotalsOnExit(tag string) {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-ch
		logTunnelTotals(tag)
		os.Exit(0)
	}()
}

func runTunnel(args []string) error {
	if len(args) == 0 {
		return errors.New("tunnel : sous-commande serve ou connect attendue")
	}
	sub, args := args[0], args[1:]
	fs := flag.NewFlagSet("tunnel "+sub, flag.ExitOnError)
	listen := fs.String("listen", "", "adresse d'écoute")
	forward := fs.String("forward", "127.0.0.1:50052", "serve : cible locale")
	remote := fs.String("remote", "", "connect : hôte:port du nœud")
	tokenFile := fs.String("token-file", "", "fichier contenant le secret partagé")
	token := fs.String("token", os.Getenv("MESHGPU_TUNNEL_TOKEN"), "secret partagé")
	pin := fs.String("pin", os.Getenv("MESHGPU_TUNNEL_PIN"), "connect : empreinte SHA-256 du certificat du nœud")
	certDir := fs.String("cert-dir", filepath.Join(configDir(), "tunnel"), "serve : dossier du certificat")
	_ = fs.Parse(args)
	secret := *token
	if *tokenFile != "" {
		b, err := os.ReadFile(*tokenFile)
		if err != nil {
			return err
		}
		secret = strings.TrimSpace(string(b))
	}
	if len(secret) < 16 {
		return errors.New("secret partagé absent ou trop court (16 caractères minimum)")
	}
	switch sub {
	case "serve":
		printTotalsOnExit("serve")
		return tunnelServe(*listen, *forward, secret, *certDir)
	case "connect":
		printTotalsOnExit("connect")
		return tunnelConnect(*listen, *remote, secret, *pin)
	}
	return fmt.Errorf("sous-commande inconnue %q", sub)
}

func loadOrCreateCert(dir string) (tls.Certificate, string, error) {
	cp, kp := filepath.Join(dir, "node.crt"), filepath.Join(dir, "node.key")
	if c, err := tls.LoadX509KeyPair(cp, kp); err == nil {
		return c, fingerprint(c.Certificate[0]), nil
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return tls.Certificate{}, "", err
	}
	certPEM, keyPEM, err := newNodeCert()
	if err != nil {
		return tls.Certificate{}, "", err
	}
	if err := os.WriteFile(cp, certPEM, 0o600); err != nil {
		return tls.Certificate{}, "", err
	}
	if err := os.WriteFile(kp, keyPEM, 0o600); err != nil {
		return tls.Certificate{}, "", err
	}
	c, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		return tls.Certificate{}, "", err
	}
	return c, fingerprint(c.Certificate[0]), nil
}

// newNodeCert creates the self-signed node certificate (P-256). deploy-node generates it on the PC so
// that the pin is known before the node starts; the private key travels only inside the owner-control
// apply-config (owner-authenticated, mesh-encrypted) and is stored 0600 on the node.
func newNodeCert() (certPEM, keyPEM []byte, err error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, nil, err
	}
	tpl := &x509.Certificate{
		SerialNumber: big.NewInt(time.Now().UnixNano()),
		Subject:      pkix.Name{CommonName: "meshgpu-node"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().AddDate(10, 0, 0),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{"meshgpu-node"},
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, tpl, &key.PublicKey, key)
	if err != nil {
		return nil, nil, err
	}
	kb, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		return nil, nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: kb}), nil
}

// pemFingerprint returns the pin of a PEM certificate.
func pemFingerprint(certPEM []byte) (string, error) {
	b, _ := pem.Decode(certPEM)
	if b == nil || b.Type != "CERTIFICATE" {
		return "", errors.New("certificat PEM invalide")
	}
	return fingerprint(b.Bytes), nil
}

func fingerprint(der []byte) string {
	s := sha256.Sum256(der)
	return hex.EncodeToString(s[:])
}

// Token proof bound to the TLS session (exported keying material) so it cannot be replayed.
func tokenProof(cs tls.ConnectionState, secret string) ([]byte, error) {
	ekm, err := cs.ExportKeyingMaterial("meshgpu-tunnel-auth", nil, 32)
	if err != nil {
		return nil, err
	}
	m := hmac.New(sha256.New, []byte(secret))
	m.Write(ekm)
	return m.Sum(nil), nil
}

func tunnelServe(listen, forward, secret, certDir string) error {
	ln, err := tunnelListen(listen, forward, certDir)
	if err != nil {
		return err
	}
	return tunnelServeOn(ln, forward, secret)
}

func tunnelListen(listen, forward, certDir string) (net.Listener, error) {
	cert, fp, err := loadOrCreateCert(certDir)
	if err != nil {
		return nil, err
	}
	ln, err := tls.Listen("tcp", listen, &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS13})
	if err != nil {
		return nil, err
	}
	log.Printf("[tunnel] serve %s -> %s (TLS 1.3) empreinte=%s", listen, forward, fp)
	return ln, nil
}

func tunnelServeOn(ln net.Listener, forward, secret string) error {
	for {
		c, err := ln.Accept()
		if err != nil {
			return err
		}
		go func(c net.Conn) {
			defer c.Close()
			tc := c.(*tls.Conn)
			_ = tc.SetDeadline(time.Now().Add(10 * time.Second))
			if err := tc.Handshake(); err != nil {
				log.Printf("[tunnel] handshake refusé de %s : %v", c.RemoteAddr(), err)
				return
			}
			want, _ := tokenProof(tc.ConnectionState(), secret)
			got := make([]byte, len(want))
			if _, err := io.ReadFull(tc, got); err != nil || subtle.ConstantTimeCompare(got, want) != 1 {
				log.Printf("[tunnel] authentification refusée de %s", c.RemoteAddr())
				return
			}
			_ = tc.SetDeadline(time.Time{})
			up, err := net.Dial("tcp", forward)
			if err != nil {
				log.Printf("[tunnel] cible %s injoignable : %v", forward, err)
				return
			}
			log.Printf("[tunnel] session authentifiée de %s", c.RemoteAddr())
			pipe(tc, up, "serve")
		}(c)
	}
}

func tunnelConnect(listen, remote, secret, pin string) error {
	if remote == "" || pin == "" {
		return errors.New("--remote et --pin sont obligatoires")
	}
	pin = strings.ToLower(strings.ReplaceAll(pin, ":", ""))
	ln, err := net.Listen("tcp", listen)
	if err != nil {
		return err
	}
	log.Printf("[tunnel] connect %s -> %s (TLS 1.3, certificat épinglé)", listen, remote)
	cfg := &tls.Config{
		MinVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true, // replaced by strict fingerprint pinning below
		VerifyPeerCertificate: func(raw [][]byte, _ [][]*x509.Certificate) error {
			if len(raw) == 0 || fingerprint(raw[0]) != pin {
				return errors.New("empreinte du certificat du nœud inattendue")
			}
			return nil
		},
	}
	for {
		c, err := ln.Accept()
		if err != nil {
			return err
		}
		go func(c net.Conn) {
			defer c.Close()
			tc, err := tls.DialWithDialer(&net.Dialer{Timeout: 10 * time.Second}, "tcp", remote, cfg)
			if err != nil {
				log.Printf("[tunnel] connexion au nœud %s impossible : %v", remote, err)
				return
			}
			proof, err := tokenProof(tc.ConnectionState(), secret)
			if err == nil {
				_, err = tc.Write(proof)
			}
			if err != nil {
				tc.Close()
				return
			}
			pipe(c, tc, "connect")
		}(c)
	}
}

func pipe(a, b net.Conn, tag string) {
	var cnt counters
	start := time.Now()
	done := make(chan struct{}, 2)
	cp := func(dst, src net.Conn, n, total *atomic.Int64) {
		_, _ = io.Copy(countingWriter{dst, n, total}, src)
		if cw, ok := dst.(interface{ CloseWrite() error }); ok {
			_ = cw.CloseWrite()
		}
		done <- struct{}{}
	}
	go cp(b, a, &cnt.up, &tunnelTotals.up)
	go cp(a, b, &cnt.down, &tunnelTotals.down)
	<-done
	<-done
	b.Close()
	if cnt.up.Load()+cnt.down.Load() < 1<<20 {
		return // control-sized sessions (device/memory queries) are not logged
	}
	log.Printf("[tunnel] %s session fermée : %.2f MiB envoyés, %.2f MiB reçus, %s", tag,
		float64(cnt.up.Load())/1048576, float64(cnt.down.Load())/1048576, time.Since(start).Round(time.Millisecond))
}

// countingWriter counts bytes as they flow, so live totals include sessions still open.
type countingWriter struct {
	w            io.Writer
	session, all *atomic.Int64
}

func (c countingWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.session.Add(int64(n))
	c.all.Add(int64(n))
	return n, err
}
