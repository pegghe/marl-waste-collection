# marl-waste-collection

Il codice del progetto è organizzato in due cartelle:

- `legacy_collection/`: implementazione precedente, con codice, test, modelli e risultati disponibili localmente.
- `team_collection/`: ambiente di raccolta e consegna delle bottiglie, con MASB3 e sensori legacy. Vedi il [README dedicato](team_collection/README.md).

La documentazione delle versioni è raccolta in [`docs/`](docs/): [V1](docs/V1.md), [V2](docs/V2.md), [V3](docs/V3.md), [V4](docs/V4.md) e [V5](docs/V5.md).

Per eseguire il progetto precedente, partire dalla sua directory:

```bash
cd legacy_collection
pip install -r requirements.txt
python robot_experiment.py evaluate --render
```

I dettagli e i comandi delle diverse modalità sono nel [README precedente](legacy_collection/README.md).

Per eseguire il training nel nuovo esperimento:

```bash
cd team_collection
python -m pip install -r requirements.txt
python experiment.py -c 1a1b -t 600000 -n pickup_delivery
```

Per valutare una policy e aprire la simulazione grafica, usare `-l PERCORSO --human`, come descritto nel README dedicato.
