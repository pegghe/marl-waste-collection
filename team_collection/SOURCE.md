# Provenienza e modifiche locali

La base deriva da `multiblock_push_ray_v0.py` e `train_block_push.py` di `/home/rl/Multiagents/masb3-experiments` (commit `046c1d6746ee5d344321f9e85150c8b6c0e76f86`). MASB3 proviene da `/home/rl/Multiagents/masb3` (commit `2fe7cdadfb2990928fc426be5c546b3150adef5c`). Geometrie, prato e raycaster sono stati ripresi dal legacy.

Il task attuale è in `multibottle_collection_v0.py`, classe `MultiBottleCollection`. La versione di spinta è stata sostituita dal ciclo generale raccolta–trasporto–consegna, con capacità uno e posizioni note. I conteggi provengono da `-c`, senza casi speciali per un robot o una bottiglia.

Restano originali la libreria MASB3, la base swarm, il supporto camera e i preset. `experiment.py` mantiene le chiamate originali di training e valutazione, ma seleziona il nuovo ambiente e il prefisso `bottle_collection`. `raycast.py` resta una copia del raycaster legacy.

`physical_models.py` mantiene il quadrupede dinamico e usa la stessa geometria di ogni bottiglia come corpo mocap: fermo quando disponibile, solidale al trasportatore dopo il pickup, fuori scena alla consegna. Non ci sono proxy nascosti; il trasporto è cinematico e non aggiunge la massa del carico al robot.

`robot_sensors.py` mantiene i 63 valori dei raggi e costruisce un nuovo schema a slot da 255 valori predefiniti: stato proprio, stazione, bottiglie note e compagni. I vettori sono nel riferimento del robot. Capacità degli slot e numero di entità reali sono distinti.

Il reward degli eventi è condiviso: +1 pickup, +10 consegna, −0,01 per decisione non conclusiva. Si aggiunge un premio individuale di progresso (distanza precedente meno attuale, coefficiente 1,0 per metro): verso la bottiglia nota e disponibile più vicina a robot vuoto, verso la stazione a robot pieno. La disponibilità viene mantenuta uguale per le due misure per evitare salti al cambio di carico o dei target disponibili. I vecchi termini di spinta e assegnazione sono stati eliminati. Le regole non comandano destinazioni o percorsi; solo eventi simultanei entro il raggio di pickup sono arbitrati per impedire duplicati.

`source_manifest.json` conserva gli hash originali e quelli locali, oltre agli asset e moduli aggiunti. I checkpoint storici non sono modificati e non sono compatibili con il nuovo schema delle osservazioni. Nessuna policy cooperativa o di raccolta è dichiarata appresa dai soli test software.
