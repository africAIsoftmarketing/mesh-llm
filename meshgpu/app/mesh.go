package main

import (
	"encoding/json"
	"errors"
	"log"
	"net"
	"sort"
)

// runForward relays a TCP port inside the container (used for the loopback-only mesh-llm console).
func runForward(args []string) error {
	if len(args) != 2 {
		return errors.New("forward ÉCOUTE CIBLE attendus")
	}
	ln, err := net.Listen("tcp", args[0])
	if err != nil {
		return err
	}
	log.Printf("[forward] %s -> %s", args[0], args[1])
	for {
		c, err := ln.Accept()
		if err != nil {
			return err
		}
		go func(c net.Conn) {
			defer c.Close()
			t, err := net.Dial("tcp", args[1])
			if err != nil {
				return
			}
			pipe(c, t, "forward")
		}(c)
	}
}

type Peer struct {
	ID      string   `json:"id"`
	Host    string   `json:"hostname"`
	Role    string   `json:"role"`
	State   string   `json:"state"`
	VRAMGB  float64  `json:"vram_gb"`
	RTTms   float64  `json:"rtt_ms"`
	Version string   `json:"version"`
	Models  []string `json:"serving_models"`
	Score   float64  `json:"score"`
}

// rankPeers orders mesh-llm peers for stage placement: VRAM first, then round-trip time.
// Score = VRAM (GB) / (1 + RTT/20 ms): a node 20 ms away counts half as much as a local one.
func rankPeers(status json.RawMessage) []Peer {
	var st struct {
		Peers []Peer `json:"peers"`
	}
	_ = json.Unmarshal(status, &st)
	for i := range st.Peers {
		p := &st.Peers[i]
		p.Score = p.VRAMGB / (1 + p.RTTms/20)
	}
	sort.SliceStable(st.Peers, func(i, j int) bool {
		if st.Peers[i].Score != st.Peers[j].Score {
			return st.Peers[i].Score > st.Peers[j].Score
		}
		return st.Peers[i].RTTms < st.Peers[j].RTTms
	})
	return st.Peers
}
