# Provenienza e modifiche locali

La base proviene da:

- `/home/rl/Multiagents/masb3-experiments`, commit `046c1d6746ee5d344321f9e85150c8b6c0e76f86`: ambiente originale `multiblock_push_ray_v0.py`, base swarm, camera, parametri e script `train_block_push.py`.
- `/home/rl/Multiagents/masb3`, commit `2fe7cdadfb2990928fc426be5c546b3150adef5c`: pacchetto Python MASB3 completo.
- `legacy_collection`: raycaster, guscio quadrupede, sensore della testa, bottiglia e scenario prato.

I nomi storici dei sorgenti rimangono soltanto qui e nei percorsi di provenienza del manifest. Il modulo attivo è `masb3_experiments/envs/multibottle_push_ray_v0.py`, con classe `MultiBottlePushRay`.

## Stato attuale

- `experiment.py` deriva dallo script originale; usa ora `num_bottles`, `bottle_density`, prefisso `bottle_push`, 9 raggi e apertura di 120°. Conserva la pipeline `ma_train_vec → ma_train` e `ma_evaluate`.
- La base swarm, il supporto camera, i preset e MASB3 conservano i sorgenti originali.
- `raycast.py` è una copia byte per byte del raycaster legacy.
- `robot_sensors.py` adatta raggi e layout sorting da 76 valori al task di spinta delle bottiglie.
- Gli asset locali contengono guscio e bottiglia in scala 1:1, senza import runtime dal legacy. Il prato è 8 × 8 m e la camera coincide con quella del legacy.
- Robot e bottiglie sono ora corpi dinamici compound, senza mocap o proxy nascosti; rendering, collisioni e raggi usano le stesse primitive.
- Le azioni sono velocità/rotazione, il target di navigazione è la stazione, `go=1` e la specializzazione è plastica. Drone e raccolta automatica non sono presenti.

## Rinomina delle entità

Nomi di classe, modulo, variabili, metodi, body, giunti, geometrie, messaggi e risultati fanno ora riferimento alle bottiglie. La configurazione `6a1b` indica sei agenti e una bottiglia. La rinomina è stata verificata confrontando osservazioni, posizioni e reward su 20 passi con gli stessi seed e azioni: risultati identici.

La successiva revisione fisica ha rimosso i proxy rettangolari: massa e inerzia derivano dalle forme effettive dei corpi.

`source_manifest.json` conserva per ogni sorgente copiato l'hash originale e, quando modificato, l'hash locale; registra anche i nuovi moduli e gli asset. I checkpoint storici non sono stati rinominati.

## Revisione delle collisioni e della dinamica

`physical_models.py` appiattisce i collegamenti rigidi degli asset locali in geometrie collidenti solidali ai body robot/bottiglia. La massa totale è distribuita sulle primitive e MuJoCo calcola centro di massa e inerzia compound. Gli asset sono ora `robot.xml` e `bottle.xml`. Le masse iniziali sono 1 kg e 50 g; forme e dimensioni sono fisse e corrispondono al legacy.

Sono stati rimossi mocap, geometrie piccole nascoste, randomizzazione rettangolare e inerzia del parallelepipedo. Il movimento planare è azionato con servocomandi di velocità e limiti di forza/coppia, mantenendo due azioni per agente. Il terreno è rappresentato dai vincoli di altezza e dagli attriti dei giunti; non sono simulati rollio, beccheggio o salti. I contatti tra gli agenti e le bottiglie sono fisici. Spawn e attribuzione dei reward sono adattati agli ingombri reali e ai contatti attivi.

La dinamica è cambiata: i risultati dei vecchi checkpoint non misurano questa versione.
