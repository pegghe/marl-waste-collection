# Team collection — raccolta e consegna

La policy controlla velocità e rotazione del robot. Le bottiglie sono note dall'inizio: un robot vuoto le raccoglie automaticamente quando è abbastanza vicino, ne trasporta una e la scarica entrando nella stazione. L'episodio termina soltanto quando tutte le bottiglie sono consegnate.

L'ambiente è generale: `-c 1a1b` sceglie un robot e una bottiglia per il primo training; `-c 2a4b` crea due robot e quattro bottiglie senza cambiare la logica. Non ci sono dispatcher, target assegnati o ritorni automatici alla stazione. Il drone non è ancora presente.

## Comandi

Dalla radice del progetto:

```bash
conda activate rl
cd team_collection
python -m pip install -r requirements.txt
python experiment.py -c 1a1b -t 600000 -n pickup_delivery
```

Valutazione del modello prodotto:

```bash
python experiment.py -c 1a1b -n pickup_delivery \
  -l policies/model_bottle_collection_PPO_1a1b_ratio_1.0_clone_-1_pickup_delivery --human
```

Il nome generato da questa versione di SB3 può non avere estensione `.zip`, a causa del punto in `ratio_1.0`. Usare il file effettivamente salvato in `policies/`.

Il budget è un punto di partenza, non un risultato di apprendimento validato. Serve una policy nuova: le vecchie osservazioni da 76 valori non sono compatibili. Per una futura prova con più robot, il formato resta uguale:

```bash
python experiment.py -c 2a4b -t 600000 -n two_robots \
  -l policies/model_bottle_collection_PPO_1a1b_ratio_1.0_clone_-1_pickup_delivery
```

La pipeline rimane `ma_train_vec → ma_train` per il training e `ma_evaluate` per la valutazione. I conteggi reali dipendono esclusivamente da `-c`; il default originale senza `-c` rimane 16 agenti e 4 bottiglie. Eseguire i comandi da questa directory per mantenere i risultati locali. `policies/` contiene i modelli finali, `checkpoints/` i salvataggi intermedi e `logs/` TensorBoard. Il nome `-n` determina nome dei risultati e seed; ripetere lo stesso nome può sovrascrivere una policy.

Le altre opzioni originali rimangono disponibili: `-w` budget in passi del mondo, `-r` frazione di agenti in apprendimento, `-p` frequenza di clonazione, `-a` algoritmo, `--backend`, `--human` e `-v` per i video. Il backend SBX richiede `requirements-sbx.txt`.

## Regole del compito

- La distanza di pickup è **8 cm tra le superfici**, non tra i centri: è raggiungibile con i corpi a dimensione reale.
- La capacità è una bottiglia. Un robot pieno continua a osservare le altre, ma non può caricarle né sostituire il proprio carico.
- Una bottiglia disponibile rimane ferma e collidente nella posizione di spawn. Non deve essere spinta.
- Al pickup la stessa bottiglia segue cinematicamente il robot, sopra il dorso. Le collisioni del carico sono disattivate e la sua massa non viene aggiunta al robot.
- Lo scarico avviene quando il centro del robot carico entra entro 0,3 m dalla stazione.
- Una consegna da parte di un robot vuoto non è possibile. Portare un oggetto a terra dentro la stazione non è una consegna.
- Le bottiglie consegnate spariscono e tornano allo spawn soltanto al reset.
- Se più robot arrivano nello stesso istante, distanza tra superfici e indice risolvono una sola raccolta. Questa è un'arbitratura dell'evento entro il raggio, non un'assegnazione preventiva dei compiti.

Le bottiglie sono corpi mocap MuJoCo: è la geometria effettiva dell'oggetto, non una copia decorativa di un proxy nascosto. I robot mantengono collisioni reali, attuatori di velocità e movimento planare; non è simulata una presa articolata.

## Osservazioni

Gli slot sono fissati dalla capacità dell'osservazione (`max_agents=16`, `max_bottles=16` nel costruttore). Non creano agenti o bottiglie aggiuntivi: quelli non presenti hanno slot a zero. Questo permette di mantenere la stessa rete nel passaggio da `1a1b` a `2a4b`. Per conteggi maggiori occorre aumentare le capacità prima del training: cambiare la capacità cambia la dimensione della rete.

Ogni robot riceve **255 valori float32**:

| Indici | Informazioni |
|---|---|
| `0:4` | Velocità XY nel riferimento del robot, velocità angolare yaw, flag pieno/vuoto |
| `4:6` | Vettore verso la stazione nel riferimento del robot |
| `6:102` | 16 slot di bottiglie, ciascuno con 6 valori |
| `102:192` | 15 slot di compagni, ciascuno con 6 valori |
| `192:255` | 63 valori dei raggi legacy |

Slot bottiglia: `[nota, dx, dy, disponibile, in_trasporto, consegnata]`. Le posizioni sono relative al robot. Gli slot non presenti o non noti sono zero; quelli consegnati conservano il flag di stato ma non la posizione fuori scena. Attualmente tutte le bottiglie esistenti sono note al reset, anche fuori dalla portata dei raggi. La maschera prepara il formato a un futuro drone, senza implementarne ora la ricerca.

Slot compagno: `[presente, dx, dy, vx, vy, pieno]`, con vettori nel riferimento del robot osservatore. Non contiene destinazioni assegnate né intenzioni programmate.

I raggi restano 9, dalla testa, con portata di 2 m e inclinazioni 0/15/30° per tre direzioni orizzontali −60/0/+60°. Ogni raggio contiene `[distanza/2, plastica, cartone, indifferenziato, ostacolo, robot, nessun_impatto]`. Terreno, proprio corpo e bottiglie caricate/consegnate sono esclusi. Non è necessario rilevare una bottiglia con un raggio per conoscerne la posizione.

## Reward

Tutti i robot ricevono gli stessi premi di squadra per gli eventi:

```text
+1 per nuova raccolta
+10 per nuova consegna
−0,01 per decisione finché il compito non è completato
```

Gli eventi sono pagati una sola volta. A questi si aggiunge un premio individuale di avvicinamento:

```text
approach_reward = 1,0 × (distanza_prima − distanza_dopo)
```

Per un robot vuoto si usa la distanza XY dalla bottiglia nota e disponibile più vicina; per un robot pieno, dalla stazione. Il coefficiente `approach_reward_scale` vale 1,0 per metro. Avvicinarsi di 2 cm aggiunge +0,02, allontanarsi di 2 cm aggiunge −0,02 e restare fermi dà zero da questa componente. Se non ci sono bottiglie disponibili, il contributo di un robot vuoto è zero.

Le due distanze sono calcolate usando gli stessi oggetti disponibili, prima di aggiornare raccolte e consegne. Cambiare carico, scoprire una bottiglia o vedere un compagno raccoglierla non genera salti artificiali nel premio. La distanza minima serve a valutare il progresso, senza riservare bottiglie o comandare movimenti: più robot possono ancora scegliere la stessa bottiglia. Non sono presenti premi di spinta, allineamento o sovraffollamento, né bonus riservati al robot più vicino a una bottiglia.

Il timeout resta a 3.000 decisioni, ognuna pari a 0,25 s simulati. Una raccolta senza consegna non è successo. `info` espone pickup, consegne, carichi, trasportatori, stato consegnato, frazione di consegna e `approach_rewards` per robot. Un training già in esecuzione continua a usare la reward caricata all'avvio; la modifica si applica ai nuovi processi.

## File principali e verifica

- `experiment.py`: configurazione CLI e pipeline MASB3.
- `masb3_experiments/envs/multibottle_collection_v0.py`: regole del compito, stato e movimento.
- `masb3_experiments/envs/robot_sensors.py`: osservazioni e raggi.
- `masb3_experiments/envs/physical_models.py`: forme reali dei corpi e attuazione planare.
- `masb3/`: libreria MASB3 locale originale.

```bash
python -m unittest discover -s tests -q
```

I test verificano pickup, trasporto, consegna, capacità, reset, eventi singoli, frame locale e padding, raggi, collisioni dei robot e pipeline di training. Un controllore presente **solo nei test** verifica che il tragitto possa essere completato attraverso le normali azioni; non viene usato dall'ambiente o dal training e non dimostra l'apprendimento della policy.
