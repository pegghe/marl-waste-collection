# Team collection — raccolta e consegna

La policy controlla velocità e rotazione durante la ricerca dei rifiuti attraverso i raggi. Un robot vuoto raccoglie automaticamente un oggetto del proprio materiale quando è abbastanza vicino, ne trasporta uno e lo scarica entrando nella stazione. Da carico si orienta automaticamente verso la stazione e procede di muso. L'episodio termina quando tutti gli oggetti raccoglibili dai team presenti sono consegnati.

L'ambiente è generale: `-c 1a1b` sceglie un robot e una bottiglia per il primo training; `-c 2a4b` crea due robot e quattro bottiglie senza cambiare la logica. Non ci sono dispatcher o rifiuti assegnati ai singoli robot. Il drone non è ancora presente.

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

Il budget è un punto di partenza, non un risultato di apprendimento validato. Serve una policy nuova: i checkpoint con osservazioni da 67 valori non sono compatibili con i 70 valori attuali. Per una futura prova con più robot, il formato resta uguale:

```bash
python experiment.py -c 2a4b -t 600000 -n two_robots \
  -l policies/model_bottle_collection_PPO_1a1b_ratio_1.0_clone_-1_pickup_delivery
```

Per usare due team con una policy condivisa, specificare un materiale per robot e per oggetto: **0 = plastica, 1 = carta/cartone, 2 = indifferenziato**. Per esempio, due robot della plastica e due del cartone, con due oggetti per materiale:

```bash
python experiment.py -c 4a4b -t 600000 -n plastic_cardboard \
  --robot-types 0 0 1 1 --waste-types 0 0 1 1
```

Per allenare solo due robot della plastica con altri materiali come distrattori:

```bash
python experiment.py -c 2a4b -t 600000 -n plastic_distractors \
  --robot-types 0 0 --waste-types 0 0 1 2
```

Gli oggetti senza un team compatibile restano visibili e non sono raccoglibili. Successo, frazione di consegna e penalità temporale considerano solo gli oggetti raccoglibili dai team presenti. Deve esserci almeno un oggetto raccoglibile.

Usare gli stessi argomenti anche in valutazione. Senza questi argomenti, robot e oggetti sono tutti di tipo plastica. I robot della plastica sono gialli, quelli della carta/cartone blu. Gli oggetti di plastica sono bottiglie, quelli di cartone scatole marroni con nastro; l'indifferenziato mantiene per ora la geometria della bottiglia. Le forme visibili sono anche quelle usate per collisioni, raggi e distanza di pickup.

La pipeline rimane `ma_train_vec → ma_train` per il training e `ma_evaluate` per la valutazione. I conteggi reali dipendono esclusivamente da `-c`; il default originale senza `-c` rimane 16 agenti e 4 bottiglie. Eseguire i comandi da questa directory per mantenere i risultati locali. `policies/` contiene i modelli finali, `checkpoints/` i salvataggi intermedi e `logs/` TensorBoard. Il nome `-n` determina nome dei risultati e seed; ripetere lo stesso nome può sovrascrivere una policy.

Le altre opzioni originali rimangono disponibili: `-w` budget in passi del mondo, `-r` frazione di agenti in apprendimento, `-p` frequenza di clonazione, `-a` algoritmo, `--backend`, `--human` e `-v` per i video. Il backend SBX richiede `requirements-sbx.txt`.

## Regole del compito

- La distanza di pickup è **8 cm tra le superfici**, non tra i centri: è raggiungibile con i corpi a dimensione reale.
- Il pickup è consentito solo quando il materiale dell'oggetto coincide con la specializzazione del robot, fissa durante l'episodio.
- La capacità è una bottiglia. Un robot pieno continua a osservare le altre, ma non può caricarle né sostituire il proprio carico.
- Una bottiglia disponibile rimane ferma e collidente nella posizione di spawn. Non deve essere spinta.
- Al pickup la stessa bottiglia segue cinematicamente il robot, sopra il dorso. Le collisioni del carico sono disattivate e la sua massa non viene aggiunta al robot.
- Da carico, il robot ruota sul posto finché la direzione della stazione è entro 15° dal muso, poi avanza. La velocità usa il valore assoluto del comando della policy; la rotazione segue la stazione tramite gli attuatori, senza cambiare istantaneamente la posa. Da vuoto, entrambi i comandi restano quelli della policy.
- La stazione ha raggio visivo 0,65 m; lo scarico avviene quando il centro del robot carico entra entro 0,6 m dal centro della stazione.
- Una consegna da parte di un robot vuoto non è possibile. Portare un oggetto a terra dentro la stazione non è una consegna.
- Le bottiglie consegnate spariscono e tornano allo spawn soltanto al reset.
- Se più robot arrivano nello stesso istante, distanza tra superfici e indice risolvono una sola raccolta. Questa è un'arbitratura dell'evento entro il raggio, non un'assegnazione preventiva dei compiti.

Le bottiglie sono corpi mocap MuJoCo: è la geometria effettiva dell'oggetto, non una copia decorativa di un proxy nascosto. I robot mantengono collisioni reali, attuatori di velocità e movimento planare; non è simulata una presa articolata.

## Osservazioni

Ogni robot riceve **70 valori float32**, indipendentemente dal numero di robot e oggetti:

| Indici | Informazioni |
|---|---|
| `0:2` | Vettore verso la stazione nel riferimento del robot, diviso per il semilato dell'arena |
| `2` | Numero di oggetti liberi del proprio materiale: esclude carichi e oggetti consegnati |
| `3` | Flag pieno/vuoto |
| `4:7` | Specializzazione one-hot: plastica `[1, 0, 0]`, cartone `[0, 1, 0]`, indifferenziato `[0, 0, 1]` |
| `7:70` | Nove raggi, ciascuno con distanza e sei categorie semantiche |

I raggi sono orizzontali, dalla testa, con portata di 2 m e angoli da −60° a +60°, ogni 15°. Ogni raggio contiene `[distanza/2, plastica, cartone, indifferenziato, ostacolo, robot, nessun_impatto]`. Terreno, proprio corpo e oggetti caricati/consegnati sono esclusi. Anche i materiali degli altri team restano visibili. Non vengono fornite le posizioni degli oggetti o dei compagni.

## Reward

I bonus di raccolta e consegna spettano al robot autore dell'evento. Il bonus di squadra riguarda solo i robot dello stesso materiale:

```text
+10 per nuova raccolta compatibile, solo all'autore
+10 per nuova consegna compatibile, solo all'autore
+3 per consegna, a ogni robot dello stesso materiale, incluso l'autore
−0,01 × frazione di oggetti raccoglibili non consegnati, a ogni robot per decisione
−0,05 per contatto con altri robot, una volta per robot per decisione
```

Gli eventi sono pagati una sola volta. A questi si aggiunge un premio individuale di avvicinamento:

```text
approach_reward = 1,0 × (distanza_prima − distanza_dopo)
```

Per un robot vuoto si usa la distanza XY dall'oggetto visibile e disponibile più vicino del proprio materiale; per un robot pieno, dalla stazione. Il coefficiente `approach_reward_scale` vale 1,0 per metro. Avvicinarsi di 2 cm aggiunge +0,02, allontanarsi di 2 cm aggiunge −0,02 e restare fermi dà zero da questa componente. Senza oggetti compatibili visibili e disponibili, il contributo di un robot vuoto è zero.

Le due distanze sono calcolate usando gli stessi oggetti disponibili, prima di aggiornare raccolte e consegne. Cambiare carico, scoprire una bottiglia o vedere un compagno raccoglierla non genera salti artificiali nel premio. La distanza minima serve a valutare il progresso, senza riservare bottiglie o comandare movimenti: più robot possono ancora scegliere la stessa bottiglia. Non sono presenti premi di spinta, allineamento o sovraffollamento, né bonus riservati al robot più vicino a una bottiglia.

Il timeout è di 2.000 decisioni nel training e 3.000 in valutazione, ognuna pari a 0,25 s simulati. Una raccolta senza consegna non è successo. `info` espone pickup, consegne, carichi, trasportatori, stato consegnato, frazione di consegna e `approach_rewards` per robot. Un training già in esecuzione continua a usare la reward caricata all'avvio; la modifica si applica ai nuovi processi.

## File principali e verifica

- `experiment.py`: configurazione CLI e pipeline MASB3.
- `masb3_experiments/envs/multibottle_collection_v0.py`: regole del compito, stato e movimento.
- `masb3_experiments/envs/robot_sensors.py`: osservazioni e raggi.
- `masb3_experiments/envs/physical_models.py`: forme reali dei corpi e attuazione planare.
- `masb3/`: libreria MASB3 locale originale.

```bash
python -m unittest discover -s tests -q
```

I test verificano pickup, trasporto, consegna, capacità, reset, eventi singoli, frame locale, specializzazioni, raggi, collisioni dei robot e pipeline di training. Un controllore presente **solo nei test** verifica che il tragitto possa essere completato attraverso le normali azioni; non viene usato dall'ambiente o dal training e non dimostra l'apprendimento della policy.
