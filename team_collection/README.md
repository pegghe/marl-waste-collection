# Team collection — multibottle con scenario e sensori legacy

Ambiente di spinta collaborativa di bottiglie, derivato dal riferimento originale e con MASB3 incluso localmente. Prato, camera, gusci quadrupedi, bottiglie e sensori provengono dal legacy. Tutta l’API corrente usa nomi riferiti alle bottiglie; il task resta di spinta fisica, senza drone, pickup o trasporto automatico. Robot e bottiglie sono ora corpi dinamici con collisioni sulle stesse forme mostrate nel rendering.

## Esecuzione

Dalla radice del progetto:

```bash
conda activate rl
cd team_collection
python -m pip install -r requirements.txt
python experiment.py -c 6a1b -t 600000 -n legacy_rays
```

Usare un nuovo nome per distinguere il training dai checkpoint precedenti. La nuova policy ha **76 input**: i precedenti checkpoint da 33 input non sono compatibili.

Dopo il training, aprire la simulazione con:

```bash
python experiment.py -c 6a1b -n legacy_rays \
  -l policies/model_bottle_push_PPO_6a1b_ratio_1.0_clone_-1_legacy_rays --human
```

Con la versione SB3 verificata il nome generato non ha estensione `.zip`, a causa del punto in `ratio_1.0`. Usare il nome effettivamente salvato in `policies/`. Per valutare senza finestra omettere `--human`; per produrre video usare `-v` al suo posto.

Ripresa del training:

```bash
python experiment.py -c 6a1b -t 600000 -n legacy_rays_continuazione \
  -l policies/model_bottle_push_PPO_6a1b_ratio_1.0_clone_-1_legacy_rays
```

## Raggi e osservazioni

Ogni robot usa gli stessi nove raggi del legacy: tre direzioni orizzontali (−60°, 0°, +60°) per ciascuna inclinazione verso il basso (0°, 15°, 30°). Origine sulla testa, a `[0.35, 0, 0.19]` rispetto al corpo; il robot poggia sulle zampe a quota 0,15 m; portata 2 m. I raggi seguono la rotazione del robot. Il terreno e il robot emittente sono esclusi; i piccoli proxy originali sono stati rimossi. Vengono rilevate le geometrie a grandezza naturale degli altri quadrupedi e delle bottiglie, solidali ai corpi dinamici, anche senza rendering. Il codice `raycast.py` è copiato dal legacy, senza dipendenze runtime da quella cartella.

| Indici | Contenuto |
|---|---|
| `0:2` | Posizione XY nel mondo |
| `2:4` | Velocità XY nel mondo |
| `4:6` | Vettore XY nel mondo verso il target di navigazione |
| `6` | Segnale `go` |
| `7:10` | Specializzazione one-hot: plastica, cartone, indifferenziato |
| `10:13` | Materiale identificato e memorizzato; zero se sconosciuto |
| `13:76` | Nove righe da sette valori, appiattite |

Ogni riga sensoriale contiene `[distanza/2, plastica, cartone, indifferenziato, ostacolo, robot, nessun_impatto]`, nello stesso ordine del legacy. Nessun impatto è codificato come `[1, 0, 0, 0, 0, 0, 1]`. Le distanze grezze sono in metri e le direzioni sono unitarie. Il materiale identificato rimane in memoria fino al reset.

Il formato è identico alla modalità sorting del legacy. Nel task attuale il target di navigazione è la **stazione**, `go=1` e tutti i robot sono specialisti di plastica. Non c'è ancora assegnazione di rifiuti o comunicazione dal drone. Le azioni restano **velocità e rotazione** multibottle, non i comandi XY del legacy: la sola uguaglianza dei 76 input non rende automaticamente trasferibili le vecchie policy legacy.

`nrays=9` e `span_angle_degrees=120` sono fissati per questa configurazione. I raggi vengono disegnati in giallo nella simulazione.

## Pipeline originale MASB3

`experiment.py` mantiene le chiamate originali: `ma_train_vec` costruisce i VecEnv e chiama `ma_train`; `ma_evaluate` esegue la valutazione. L’entrypoint usa i nomi delle bottiglie e la configurazione dei sensori legacy. Il pacchetto MASB3 locale e i preset degli algoritmi rimangono copie originali.

| Opzione | Significato |
|---|---|
| `-c 6a1b` | Sei agenti e una bottiglia |
| `-t 600000` | Transizioni di apprendimento; attiva il training |
| `-w` | Budget in passi del mondo |
| `-l PERCORSO` | Policy da caricare |
| `-a PPO` | Algoritmo, PPO per default |
| `--backend sb3` | Backend, SB3 per default |
| `-n NOME` | Nome dell'esperimento, usato anche per derivare il seed |
| `-r 0.5` | Frazione dei robot in apprendimento |
| `-p 10` | Frequenza di clonazione in episodi; default `-1`, continua |
| `--human` | Finestra durante la valutazione |
| `-v` | Video della valutazione |

Senza `-c`, la scena ha 16 robot e 4 bottiglie. Senza `-n`, il seed è casuale. I preset PPO mantengono rete `[256, 256]`, ReLU, rollout da 1.000 passi e batch `64 × numero_agenti_in_apprendimento`. PPO completa rollout interi e può superare il budget richiesto. Il limite è 3.000 decisioni per episodio; ogni decisione comprende cinque avanzamenti da 0,05 s, per 0,25 s simulati. Risultati in `policies/`, `logs/`, `checkpoints/` e `media/videos/`, relativi alla directory di avvio. Ripetere lo stesso nome può sovrascrivere una policy.

Il backend opzionale SBX richiede `python -m pip install -r requirements-sbx.txt`.

## Sorgenti

- `experiment.py`: entrypoint con nomi delle bottiglie, sensori legacy e pipeline MASB3.
- `masb3/`: libreria MASB3 originale completa, incluse le funzioni di training e valutazione.
- `masb3_experiments/envs/multibottle_push_ray_v0.py`: task di spinta e integrazione di grafica e sensori legacy.
- `masb3_experiments/envs/base_swarm_env.py`: base swarm originale.
- `masb3_experiments/envs/physical_models.py`: collisioni compound, masse, inerzie e limiti dei giunti.
- `masb3_experiments/envs/robot_sensors.py`: raggi e layout sorting legacy adattati ai robot multibottle.
- `masb3_experiments/envs/raycast.py`: copia del raycaster legacy.
- `masb3_experiments/envs/assets/robot.xml`: forme del quadrupede e sensore della testa, scala 1:1.
- `masb3_experiments/envs/assets/bottle.xml`: bottiglia orizzontale, scala 1:1.
- `source_manifest.json` e `SOURCE.md`: provenienza, hash originali e modifiche locali.

Il prato misura 8 × 8 m. La camera del legacy usa distanza 12 m, elevazione −35°, azimut 135° e centro `[0, 0, 1]`. Le primitive visibili di robot e bottiglie sono le stesse usate per le collisioni. Le zampe sono rigide, senza articolazioni attive.

## Verifica

```bash
python -m unittest discover -s tests -q
```

I test coprono provenienza, import locali, spawn, consegna, avanzamento fisico, pipeline MASB3 e sensori: posa sulla testa, direzioni, portata, esclusione del corpo proprio, classificazione delle geometrie visibili e parità delle osservazioni con il codice legacy.

## Nomi delle bottiglie nel codice

La classe è `MultiBottlePushRay`, nel modulo `masb3_experiments.envs.multibottle_push_ray_v0`. Il costruttore riceve `num_bottles`, `bottle_mass` e `robot_mass`. Body e giunti hanno nomi `bottle_0`, `bottle_0_slide_x`, `bottle_0_slide_y`, `bottle_0_yaw`; ogni bottiglia usa cinque primitive fisiche. Lo stato usa `mujoco_bottle_ids`, `bottle_geom_ids` e `pending_bottle_ids`. In `-c 6a1b`, `b` indica il numero di bottiglie.

I nuovi risultati usano il prefisso `bottle_push`. I file dei training precedenti mantengono i nomi esistenti e si possono indicare esplicitamente con `-l`, se hanno già 76 osservazioni. La successiva modifica delle collisioni ha invece cambiato la dinamica: le policy precedenti da 76 input sono caricabili come formato, ma richiedono una nuova verifica o un nuovo training.

## Geometrie e parametri fisici attuali

`physical_models.py` assembla i corpi rigidi usando le stesse primitive degli asset: torso, testa, zampe e piedi per il robot; cinque elementi cilindrici/ellissoidali per la bottiglia. Non esistono più cubetti nascosti o copie mocap. Le geometrie sono fissate al rispettivo corpo, partecipano alle collisioni e sono rilevate dai raggi. Le dimensioni del legacy sono conservate; il corpo robot viene appoggiato sulle zampe (quota 0,15 m) e la bottiglia sul suo punto più basso (quota 0,092 m).

| Parametro | Valore iniziale |
|---|---|
| Massa del robot | 1 kg |
| Massa della bottiglia | 0,05 kg |
| Inerzia | Calcolata da MuJoCo sulla geometria compound |
| Distribuzione della massa | Proporzionale ai volumi delle primitive |
| Attrito delle superfici del robot | `0.6 0.005 0.0001` |
| Attrito delle superfici della bottiglia | `0.3 0.005 0.0001` |
| Resistenza planare del robot | `0.3 × massa × 9.81` per asse XY |
| Resistenza planare della bottiglia | `0.1 × massa × 9.81` per asse XY |
| Smorzamento XY bottiglia | `0.4 × massa` |
| Smorzamento yaw bottiglia | `0.5 × inerzia attorno a Z` |
| Attrito yaw bottiglia | `0.05 × inerzia attorno a Z` |

Sono valori iniziali di simulazione, non una calibrazione sperimentale di un robot o di una bottiglia reali. Le masse si impostano nel costruttore (`robot_mass`, `bottle_mass`) e in `experiment.py`. La vecchia densità 4.000 e le forme rettangolari casuali sono state rimosse.

I robot mantengono i limiti XY ±3,5 m del legacy. La simulazione resta **planare**: traslazioni XY e rotazione yaw, senza ribaltamento, rotolamento o sollevamento. L'altezza è vincolata e il terreno non genera contatti ridondanti con questi vincoli; la resistenza al moto sul terreno è modellata con `frictionloss` dei giunti. I contatti tra robot e bottiglie e tra compagni sono invece risolti da MuJoCo sulle forme reali.

Le azioni restano velocità avanti/indietro e rotazione. Ora pilotano attuatori di velocità sui giunti: non sovrascrivono più direttamente qpos e qvel a ogni substep. I servocomandi hanno guadagno XY `100 × massa`, guadagno yaw `10 × massa`, limiti di forza XY `20 × massa` e coppia yaw `5 × massa`. Gli urti possono rallentare o bloccare il robot.

Lo spawn usa l'ingombro completo dei corpi e un margine di 5 cm, in un disco di raggio 3 m nel prato 8 × 8 m. Le bottiglie nascono interamente fuori dalla stazione. Nei reward di contributo, progresso e sovraffollamento il contatto reale sostituisce la vecchia soglia di 10 cm tra i centri. I premi numerici (+100 consegna, +0,1 contatto allineato, progresso ×200) rimangono; con massa 50 g il numero ottimale di spintori della formula attuale vale 1. Il successo resta basato sul centro della bottiglia entro 0,3 m dalla stazione.

Per il nuovo training usare un nome distinto, ad esempio:

```bash
python experiment.py -c 6a1b -t 600000 -n physical_bottles
```
