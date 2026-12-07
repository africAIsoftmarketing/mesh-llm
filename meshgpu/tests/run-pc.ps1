#Requires -Version 5.1
# MeshGPU - tests d'acceptation e-GPU côté PC (§8). Produit resultats-tests.zip.
# Exemple :
#   .\run-pc.ps1 -ModelDir D:\Modeles -Model gros-70b-q4.gguf -NodeAddr 10.0.0.5:7443 -Pin <sha256> -Token <secret> -NodeSsh user@10.0.0.5
param(
  [Parameter(Mandatory=$true)][string]$ModelDir,
  [Parameter(Mandatory=$true)][string]$Model,
  [Parameter(Mandatory=$true)][string]$NodeAddr,
  [Parameter(Mandatory=$true)][string]$Pin,
  [Parameter(Mandatory=$true)][string]$Token,
  [string]$RefModel = "",
  [string]$NodeSsh = "",
  [string]$Image = "ghcr.io/meshgpu/meshgpu:cuda12-b12600",
  [string]$TensorSplit = "",
  [int]$Ctx = 2048,
  [string]$LMStudioRuntime = "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.80.1"
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$Out = Join-Path $PSScriptRoot ("resultats-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force $Out | Out-Null
$Log = Join-Path $Out "resultats.txt"
$Verdicts = [ordered]@{}
function W($m) { $m | Tee-Object -FilePath $Log -Append }
function Sec($t) { W ""; W ("=" * 78); W "== $t"; W ("=" * 78) }
function Verdict($k, $v, $why) { $Verdicts[$k] = "$v - $why"; W ">>> $k : $v ($why)" }
function Run($label, [scriptblock]$sb) { W "`n$ $label"; $r = & $sb 2>&1 | Out-String; W $r; return $r }
function NodeCmd($cmd) { if ($NodeSsh) { ssh -o BatchMode=yes $NodeSsh $cmd 2>&1 | Out-String } else { "(pas de -NodeSsh : lancez tests/run-node.sh sur le nœud)" } }
function NodeVramUsedMiB { $s = NodeCmd "nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits"; W "nœud nvidia-smi: $s"; if ($s -match '(\d+),\s*(\d+)') { return @([int]$matches[1], [int]$matches[2]) }; return $null }
function PcVramUsedMiB { $s = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1); if ($s) { [int]$s } else { -1 } }
function PcRamUsedMiB { $o = Get-CimInstance Win32_OperatingSystem; [int](($o.TotalVisibleMemorySize - $o.FreePhysicalMemory) / 1024) }
# the tunnel secret goes through a private env file outside the results folder: it never appears
# in a command line nor in resultats-tests.zip (which you send back)
$SecretEnv = Join-Path $env:TEMP ("meshgpu-test-" + [guid]::NewGuid().ToString("N") + ".env")
[IO.File]::WriteAllText($SecretEnv, "MESHGPU_TUNNEL_TOKEN=$Token`n")
$Envs = @("--env-file",$SecretEnv,"-e","MESHGPU_MODE=remote","-e","NODE_ADDR=$NodeAddr","-e","MESHGPU_TUNNEL_PIN=$Pin","-e","MESHLLM_LOG=1")
$Api = "http://127.0.0.1:8080"
function StartEngine($name, $devices, $model, $extra) {
  docker rm -f $name 2>$null | Out-Null
  $a = @("run","-d","--name",$name,"--gpus","all","-p","127.0.0.1:8080:8080","-p","127.0.0.1:11434:11434","-v","${ModelDir}:/models:ro") + $Envs +
       @("-e","MODEL=/models/$model","-e","DEVICES=$devices","-e","NGL=999","-e","CTX=$Ctx","-e","TENSOR_SPLIT=$TensorSplit","-e","EXTRA_ARGS=$extra",$Image,"serve")
  W "$ docker $($a -join ' ')" ; docker @a | Out-Null
  for ($i = 0; $i -lt 600; $i++) {
    try { $h = Invoke-RestMethod "$Api/health" -TimeoutSec 2; if ($h.status -eq "ok") { return $true } } catch {}
    if (-not (docker ps -q -f "name=$name")) { W "le conteneur $name s'est arrêté"; return $false }
    Start-Sleep 1
  }
  return $false
}
function Complete($prompt, $n, $timeout = 600) {
  $b = @{ prompt = $prompt; n_predict = $n; temperature = 0; seed = 42; cache_prompt = $false } | ConvertTo-Json
  Invoke-RestMethod -Method Post "$Api/completion" -Body $b -ContentType "application/json; charset=utf-8" -TimeoutSec $timeout
}
function SaveLogs($name) { docker logs $name > (Join-Path $Out "$name.log") 2>&1 }
$Prompt = "Explique en trois phrases le fonctionnement d'un GPU externe."

Sec "0. Environnement"
Run "versions" { $PSVersionTable.PSVersion; docker version --format '{{.Server.Version}}'; wsl --status; nvidia-smi -L } | Out-Null
Run "image" { docker pull $Image } | Out-Null
Run "GPU dans Docker" { docker run --rm --gpus all --entrypoint nvidia-smi $Image -L } | Out-Null

Sec "1. --list-devices : CUDA0 et MeshLLM0, VRAM = VRAM libre du nœud (±5 %)"
$nv = NodeVramUsedMiB
$ld = Run "list-devices" { docker run --rm --gpus all @Envs $Image list-devices }
$hasCuda = $ld -match "CUDA0"; $m = [regex]::Match($ld, "MeshLLM0:.*?\((\d+) MiB, (\d+) MiB free\)")
if ($hasCuda -and $m.Success) {
  $free = [int]$m.Groups[2].Value
  if ($nv) { $d = [math]::Abs($free - $nv[1]) / [math]::Max(1, $nv[1]); Verdict "T1" ($(if ($d -le 0.05) {"OK"} else {"ECHEC"})) ("MeshLLM0 libre $free MiB, nœud libre $($nv[1]) MiB, écart {0:P1}" -f $d) }
  else { Verdict "T1" "PARTIEL" "CUDA0 et MeshLLM0 ($free MiB libre) vus ; VRAM nœud à comparer avec run-node.sh" }
} else { Verdict "T1" "ECHEC" "CUDA0=$hasCuda MeshLLM0=$($m.Success)" }

Sec "4a. Référence entièrement locale (température 0, graine 42)"
$ref = $null
$refM = $(if ($RefModel) { $RefModel } else { $Model })
docker rm -f meshgpu-ref 2>$null | Out-Null
$ra = @("run","-d","--name","meshgpu-ref","--gpus","all","-p","127.0.0.1:8080:8080","-v","${ModelDir}:/models:ro","-e","MESHGPU_MODE=local","-e","MODEL=/models/$refM","-e","DEVICES=none","-e","NGL=0","-e","CTX=$Ctx",$Image,"serve")
docker @ra | Out-Null
for ($i = 0; $i -lt 900; $i++) { try { if ((Invoke-RestMethod "$Api/health" -TimeoutSec 2).status -eq "ok") { break } } catch {}; Start-Sleep 1 }
try { $ref = (Complete $Prompt 64 1800).content; W "référence CPU : $ref" } catch { W "référence impossible : $_" }
SaveLogs "meshgpu-ref"; docker rm -f meshgpu-ref | Out-Null

Sec "2. Chargement -dev CUDA0,MeshLLM0 : VRAM du nœud augmente, RAM/VRAM PC non"
$n0 = NodeVramUsedMiB; $pv0 = PcVramUsedMiB; $pr0 = PcRamUsedMiB
$ok = StartEngine "meshgpu-e1" "CUDA0,MeshLLM0" $Model ""
$n1 = NodeVramUsedMiB; $pv1 = PcVramUsedMiB; $pr1 = PcRamUsedMiB
$l1 = docker logs meshgpu-e1 2>&1 | Out-String
$remoteMiB = ([regex]::Matches($l1, "remote buffer ([\d.]+) MiB") | ForEach-Object { [double]$_.Groups[1].Value } | Measure-Object -Sum).Sum
$mshMiB = ([regex]::Matches($l1, "MeshLLM0 model buffer size\s*=\s*([\d.]+) MiB") | ForEach-Object { [double]$_.Groups[1].Value } | Measure-Object -Sum).Sum
W "PC : VRAM $pv0 -> $pv1 MiB ; RAM $pr0 -> $pr1 MiB ; buffers MeshLLM0 annoncés $mshMiB MiB ; buffers distants $remoteMiB MiB"
if (-not $ok) { Verdict "T2" "ECHEC" "le moteur n'a pas démarré (voir meshgpu-e1.log)" }
elseif ($n0 -and $n1) {
  $dn = $n1[0] - $n0[0]; $dr = $pr1 - $pr0
  $v = $(if ($dn -ge 0.8 * $mshMiB -and $dr -lt 0.5 * $mshMiB) {"OK"} else {"ECHEC"})
  Verdict "T2" $v "VRAM nœud +$dn MiB pour $mshMiB MiB de couches MeshLLM0 ; RAM PC +$dr MiB"
} else { Verdict "T2" "PARTIEL" "chargé ; comparer la VRAM nœud via run-node.sh (+$mshMiB MiB attendus)" }

Sec "3/4/8. Génération : sous-graphes sur le nœud, fidélité, mesures"
$r = $null
try { $r = Complete $Prompt 64; W "MeshGPU : $($r.content)"; W ($r.timings | ConvertTo-Json) } catch { W "génération en échec : $_" }
W (NodeCmd "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv")
$l1 = docker logs meshgpu-e1 2>&1 | Out-String
$gc = ([regex]::Matches($l1, "graph_compute #")).Count
Verdict "T3" ($(if ($gc -gt 0 -and $l1 -notmatch "MODE DIAGNOSTIC LOCAL") {"PARTIEL"} else {"ECHEC"})) "$gc sous-graphes confiés à MeshLLM0 côté PC ; preuve d'exécution GPU nœud dans run-node.sh"
if ($ref -and $r) { Verdict "T4" ($(if ($ref -eq $r.content) {"OK"} else {"ECART"})) "texte identique à la référence CPU : $($ref -eq $r.content) (seuil documenté : docs/choix-techniques.md §5.4)" } else { Verdict "T4" "NON MESURE" "référence ou génération absente" }
$rtt = [regex]::Match($l1, "connected to stage worker .*? in ([\d.]+) ms")
if ($r) {
  $tps = $r.timings.predicted_per_second; $ms = $r.timings.predicted_per_token_ms
  $ceil = $(if ($rtt.Success -and [double]$rtt.Groups[1].Value -gt 0) { [math]::Round(1000 / [double]$rtt.Groups[1].Value, 1) } else { "?" })
  Verdict "T8" "MESURE" ("prompt {0:N1} t/s, génération {1:N1} t/s, {2:N1} ms/token, RTT connexion {3} ms, plafond ~{4} t/s (1 aller-retour/token)" -f $r.timings.prompt_per_second, $tps, $ms, $rtt.Groups[1].Value, $ceil)
}

Sec "7. KV : 2 requêtes parallèles, décalage de contexte, annulation puis relance"
$jobs = 1..2 | ForEach-Object { $p = "Requête $_ : compte de 1 à 30."; Start-Job -ArgumentList $Api, $p { param($a, $p) $b = @{ prompt = $p; n_predict = 48; temperature = 0; seed = 42 } | ConvertTo-Json; (Invoke-RestMethod -Method Post "$a/completion" -Body $b -ContentType "application/json; charset=utf-8" -TimeoutSec 900).content } }
$par = $jobs | Wait-Job -Timeout 900 | Receive-Job; W "parallèles : $($par -join ' ||| ')"
$seq = 1..2 | ForEach-Object { try { (Complete "Requête $_ : compte de 1 à 30." 48).content } catch { "ERR" } }
$kvPar = ($par.Count -eq 2 -and $par[0] -eq $seq[0] -and $par[1] -eq $seq[1])
$long = $null; try { $long = Complete ("Raconte une très longue histoire. " * 8) ($Ctx + 256) 1800; W "longue : $($long.tokens_predicted) tokens, tronqué=$($long.truncated)" } catch { W "décalage de contexte en échec : $_" }
$cancel = Start-Job -ArgumentList $Api { param($a) $b = @{ prompt = "Écris un long poème."; n_predict = 400; temperature = 0 } | ConvertTo-Json; Invoke-RestMethod -Method Post "$a/completion" -Body $b -ContentType "application/json" -TimeoutSec 900 }
Start-Sleep 3; Stop-Job $cancel; Remove-Job $cancel -Force
$again = $null; try { $again = Complete $Prompt 64 } catch {}
Verdict "T7" ($(if ($kvPar -and $long -and $again -and $r -and $again.content -eq $r.content) {"OK"} else {"ECART"})) "parallèle=séquentiel:$kvPar décalage:$([bool]$long) relance identique:$($again -and $r -and $again.content -eq $r.content)"

Sec "9. API OpenAI et Ollama (LM Studio : plugin OpenAI-compatible -> http://127.0.0.1:8080/v1)"
try { $c = Invoke-RestMethod -Method Post "$Api/v1/chat/completions" -ContentType "application/json; charset=utf-8" -Body (@{ model = $Model; temperature = 0; max_tokens = 32; messages = @(@{ role = "user"; content = "Bonjour" }) } | ConvertTo-Json -Depth 4); W "OpenAI : $($c.choices[0].message.content)"; $oa = $true } catch { W "OpenAI : $_"; $oa = $false }
try { $o = Invoke-RestMethod "http://127.0.0.1:11434/api/tags"; W "Ollama tags : $($o | ConvertTo-Json -Depth 4)" } catch { W "Ollama : $_" }
$lm = Read-Host "Dans LM Studio (plugin OpenAI-compatible, URL http://127.0.0.1:8080/v1), envoyez 'Bonjour'. A-t-il répondu ? (o/n)"
Verdict "T9" ($(if ($oa -and $lm -match '^o') {"OK"} else {"ECHEC"})) "client OpenAI=$oa LM Studio=$lm"
# graceful stop: the tunnel prints its byte totals on SIGTERM (needed by T5)
docker stop -t 30 meshgpu-e1 | Out-Null; SaveLogs "meshgpu-e1"; docker rm -f meshgpu-e1 | Out-Null

Sec "5. Second chargement du même modèle : octets de poids envoyés ≈ 0"
$ok2 = StartEngine "meshgpu-e2" "CUDA0,MeshLLM0" $Model ""
try { Complete "Bonjour" 4 | Out-Null } catch {}
docker stop -t 30 meshgpu-e2 | Out-Null; SaveLogs "meshgpu-e2"
function TunnelSentMiB($log) {
  $t = Get-Content (Join-Path $Out $log) -Raw
  $m = [regex]::Matches($t, "\[tunnel\] total connect : ([\d.]+) MiB envoyés") | Select-Object -Last 1
  if ($m) { return $m }
  return [regex]::Matches($t, "session fermée : ([\d.]+) MiB envoyés") | Select-Object -Last 1
}
$t1 = TunnelSentMiB "meshgpu-e1.log"; $t2 = TunnelSentMiB "meshgpu-e2.log"
if ($t1 -and $t2) { $a1 = [double]$t1.Groups[1].Value; $a2 = [double]$t2.Groups[1].Value; Verdict "T5" ($(if ($a2 -lt [math]::Max(64, 0.02 * $mshMiB)) {"OK"} else {"ECHEC"})) "1er chargement $a1 MiB envoyés, 2e $a2 MiB (activations incluses)" } else { Verdict "T5" "NON MESURE" "compteurs de session absents des journaux" }
docker rm -f meshgpu-e2 2>$null | Out-Null

Sec "6. Nœud coupé pendant la génération : erreur claire, aucun repli local"
$ok3 = StartEngine "meshgpu-e3" "CUDA0,MeshLLM0" $Model ""
$gen = Start-Job -ArgumentList $Api { param($a) $b = @{ prompt = "Écris un très long texte."; n_predict = 2000; temperature = 0 } | ConvertTo-Json; try { Invoke-RestMethod -Method Post "$a/completion" -Body $b -ContentType "application/json" -TimeoutSec 600 } catch { "ERREUR: $_" } }
Start-Sleep 8
$tp = (docker exec meshgpu-e3 cat /tmp/meshgpu-tunnel.pid 2>$null | Select-Object -First 1)
W "coupure du tunnel (PID $tp) - simule la perte du nœud"; docker exec meshgpu-e3 kill -9 $tp 2>&1 | Out-Null
$res = $gen | Wait-Job -Timeout 300 | Receive-Job; W "résultat client : $res"
Start-Sleep 5; SaveLogs "meshgpu-e3"
$l3 = Get-Content (Join-Path $Out "meshgpu-e3.log") -Raw
$clear = $l3 -match "node lost|unreachable|crashed|no local fallback|injoignable|Remote RPC server"
$fallback = $l3 -match "MODE DIAGNOSTIC LOCAL|local delegation"
$after = $null; try { $after = Complete "Bonjour" 8 60 } catch { W "après coupure : $_" }
Verdict "T6" ($(if ($clear -and -not $fallback -and -not $after) {"OK"} else {"ECHEC"})) "erreur explicite=$clear repli local=$fallback réponse après coupure=$([bool]$after)"
docker rm -f meshgpu-e3 2>$null | Out-Null

Sec "10. Diagnostic d'injection native LM Studio (§5.3)"
$exe = Join-Path $PSScriptRoot "..\MeshGPU.exe"; $dll = Join-Path $PSScriptRoot "..\ggml-meshllm.dll"
if (Test-Path $exe) { Run "diag-lmstudio" { & $exe diag-lmstudio $LMStudioRuntime $dll } | Out-Null }
if ((Test-Path "$LMStudioRuntime\llama-server.exe") -and (Test-Path $dll)) {
  $env:GGML_BACKEND_PATH = (Resolve-Path $dll).Path; $env:MESHLLM_MODE = "local"; $env:MESHLLM_LOG = "1"
  $o = Run "llama-server.exe LM Studio --list-devices avec GGML_BACKEND_PATH" { & "$LMStudioRuntime\llama-server.exe" --list-devices }
  Remove-Item env:GGML_BACKEND_PATH, env:MESHLLM_MODE
  Verdict "T10" ($(if ($o -match "MeshLLM0") {"CHARGEE"} else {"NON CHARGEE"})) "le runtime LM Studio $(if ($o -match 'MeshLLM0') {'charge'} else {'ne charge pas'}) la DLL via GGML_BACKEND_PATH (sinon : voie conteneur + plugin OpenAI)"
} else { Verdict "T10" "NON MESURE" "runtime LM Studio 2.80.1 ($LMStudioRuntime) ou ggml-meshllm.dll ($dll) absent" }

Remove-Item $SecretEnv -ErrorAction SilentlyContinue

Sec "SYNTHESE"
$Verdicts.GetEnumerator() | ForEach-Object { W ("{0} : {1}" -f $_.Key, $_.Value) }
W "Les tests 2, 3, 5 et 6 prouvent l'e-GPU. Joindre aussi la sortie de tests/run-node.sh."
$zip = Join-Path $PSScriptRoot "resultats-tests.zip"
Remove-Item $zip -ErrorAction SilentlyContinue; Compress-Archive -Path "$Out\*" -DestinationPath $zip
Write-Host "`nRésultats : $zip"
