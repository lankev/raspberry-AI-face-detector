# Raspberry AI Web App

## Fichiers
- `app.py` : application Flask + OpenCV
- `templates/index.html` : interface web
- `student-event.service` : service systemd pour démarrage automatique

## Installation sur le Raspberry
```bash
sudo apt update
sudo apt install -y python3-flask python3-opencv opencv-data
```

## Lancement manuel
```bash
cd ~/Student_Event/v1/model
python3 app.py
```

## Lancer au démarrage
```bash
sudo cp student-event.service /etc/systemd/system/student-event.service
sudo systemctl daemon-reload
sudo systemctl enable student-event.service
sudo systemctl start student-event.service
```

## Adresse web
```bash
hostname -I
```

Puis ouvrir :
`http://IP_DU_RASPBERRY:5000`
