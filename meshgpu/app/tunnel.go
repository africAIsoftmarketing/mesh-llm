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
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"
)

type counters struct{ up, down atomic.Int64 }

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
		return tunnelServe(*listen, *forward, secret, *certDir)
	case "connect":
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
	key, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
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
		return tls.Certificate{}, "", err
	}
	kb, _ := x509.MarshalECPrivateKey(key)
	_ = os.WriteFile(cp, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600)
	_ = os.WriteFile(kp, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: kb}), 0o600)
	c, err := tls.LoadX509KeyPair(cp, kp)
	return c, fingerprint(der), err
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
	cert, fp, err := loadOrCreateCert(certDir)
	if err != nil {
		return err
	}
	ln, err := tls.Listen("tcp", listen, &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS13})
	if err != nil {
		return err
	}
	log.Printf("[tunnel] serve %s -> %s (TLS 1.3) empreinte=%s", listen, forward, fp)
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
				log.Printf("[tunnel] connexion au nœud impossible : %v", err)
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
	cp := func(dst, src net.Conn, n *atomic.Int64) {
		w, _ := io.Copy(dst, src)
		n.Add(w)
		if cw, ok := dst.(interface{ CloseWrite() error }); ok {
			_ = cw.CloseWrite()
		}
		done <- struct{}{}
	}
	go cp(b, a, &cnt.up)
	go cp(a, b, &cnt.down)
	<-done
	<-done
	b.Close()
	if cnt.up.Load()+cnt.down.Load() < 1<<20 {
		return // control-sized sessions (device/memory queries) are not logged
	}
	log.Printf("[tunnel] %s session fermée : %.2f MiB envoyés, %.2f MiB reçus, %s", tag,
		float64(cnt.up.Load())/1048576, float64(cnt.down.Load())/1048576, time.Since(start).Round(time.Millisecond))
}
