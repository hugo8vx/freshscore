# FreshScore 🍌

Site de démonstration d'un projet étudiant de vision par ordinateur : une IA qui estime la maturité
d'une banane sur une photo (score de 0 à 100) pour ajuster son prix et réduire le gaspillage.

**Démo :** https://hugo8vx.github.io/freshscore/

Le modèle (MobileNetV2 + une couche apprise sur 5 stades ordonnés, exporté en ONNX) tourne
directement dans le navigateur avec ONNX Runtime Web : les photos et l'image de la caméra
ne quittent jamais l'appareil. La grille de prix affichée est une hypothèse de démonstration.
