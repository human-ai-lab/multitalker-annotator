# Setting up the shared server

One computer runs the annotator for everybody; the annotators only need a browser. This page is the way from an empty
machine to people working, and what to do on ordinary and on bad days. What each option means and which rules apply is in the
README under [Shared server](../README.md#shared-server-several-annotators-accounts).

The examples use these places; change them as you like, in every example:

| Place | What is there |
|---|---|
| `/srv/annotator/app` | this repository |
| `/srv/annotator/state` | accounts, progress, mail settings (`--state`) |
| `/srv/annotator/assignments.json` | who annotates what |
| `/srv/recordings` | the session folders of the recorder, aligned. **The transcripts are saved inside them.** |
| `annotate.lab.example` | the address people open |

## 1. Install

Python 3.12 or newer. `ffmpeg` is optional (face videos seek faster with it).

```bash
sudo useradd --system --create-home --home-dir /srv/annotator annotator
sudo -u annotator git clone https://github.com/human-ai-lab/multitalker-annotator /srv/annotator/app
cd /srv/annotator/app
sudo -u annotator python3 -m venv .venv
sudo -u annotator .venv/bin/pip install -r requirements.txt -c constraints.txt
```

`constraints.txt` holds the exact versions the tests were run with. The user `annotator` must be able to write in
`/srv/recordings`.

Bring new recordings with a copy that never deletes, for example `rsync -a recordings/ server:/srv/recordings/`. With
`--delete` it would remove every transcript, because they are in the same folders.

## 2. Accounts

```bash
cd /srv/annotator/app
sudo -u annotator .venv/bin/python -m tools.accounts --state /srv/annotator/state add you@lab.example --name "Your name" --code admin --role admin
sudo -u annotator .venv/bin/python -m tools.accounts --state /srv/annotator/state add chie@lab.example --name Chie --code r1
```

Each command prints a temporary password once; the person chooses their own at the first sign-in. The **code** (`r1`) goes into
file names and stays with the person: it cannot be changed later.

If an annotator also **took part** in recordings, say which ids they have there, or they could open a recording they spoke in:
`--id` is their user id in the scheduler, `--also ABC` the three letters typed in for a recording started by hand. Both can be added
later with `tools.accounts edit chie@lab.example --also ABC`.

## 3. Assignments

`/srv/annotator/assignments.json`, one entry for each person and recording:

```json
{"assignments": [
  {"id": "a1", "session": "20261221_070000_Blue_02_x", "user": "r1", "due": "2027-01-15"},
  {"id": "a2", "session": "20261221_070000_Blue_02_x", "user": "r2", "due": "2027-01-15"}]}
```

`session` is the name of the recording's folder, `user` the person's code. Save the file and the server uses it within seconds, without
a restart. If it has a mistake, the server goes on with the last good version and says so in the progress report.

## 4. The service

`/etc/systemd/system/annotator.service`:

```ini
[Unit]
Description=Multitalker annotator
Wants=network-online.target
After=network-online.target

[Service]
User=annotator
WorkingDirectory=/srv/annotator/app
ExecStart=/srv/annotator/app/.venv/bin/python -m tools.annotate /srv/recordings --no-open \
    --serve --auth accounts --state /srv/annotator/state --assignments /srv/annotator/assignments.json \
    --public-url https://annotate.lab.example --behind-proxy
Restart=on-failure
RestartSec=5
UMask=0027
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ReadWritePaths=/srv/annotator /srv/recordings

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now annotator
journalctl -u annotator -n 30        # lines starting with "!" are things to put right
```

For the pilot, add `--pilot /srv/pilot` (and `--corpus`, if HAI001-dataset is not next to `app`) to `ExecStart`, `/srv/pilot` to
`ReadWritePaths`, and a `pilot_id` to the assignments.

The server listens on this machine only (127.0.0.1:8765). People reach it through the HTTPS proxy of the next step, so do not add
`--host` here: it would let anybody in the network go around the proxy.

## 5. HTTPS

**Caddy** gets and renews the certificate by itself. `/etc/caddy/Caddyfile`:

```caddyfile
annotate.lab.example {
    reverse_proxy 127.0.0.1:8765
}
```

**or nginx**, with a certificate you have:

```nginx
server {
    listen 443 ssl;
    server_name annotate.lab.example;
    ssl_certificate     /etc/ssl/annotate/fullchain.pem;
    ssl_certificate_key /etc/ssl/annotate/privkey.pem;

    client_max_body_size 64m;      # a transcript is saved in one piece; the default of 1 MB is too little for a long one
    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_buffering off;       # audio and video go straight through instead of into temporary files
        proxy_read_timeout 300s;
    }
}
```

The annotator needs a host name of its own, not a path below another site. If the proxy is on another machine, start the annotator with
`--host <its address>` and `--proxy-ip <the proxy's address>`, and let the firewall admit only the proxy to that port.

**Without a proxy**, for a lab network with a certificate of its own: leave `--behind-proxy` out and add
`--host 0.0.0.0 --ssl-certfile cert.pem --ssl-keyfile key.pem`, with the port in the address:
`--public-url https://annotate.lab.example:8765`.

## 6. Check it

```bash
curl https://annotate.lab.example/healthz        # {"ok":true}; for a monitoring system too: 503 when the recordings are not there
```

Then sign in as the admin and open `https://annotate.lab.example/annotate/report`. An orange box there names every assignment that
cannot work: a recording that does not exist, a person without an account, somebody who spoke in the recording. Finally, sign in
once as an annotator, open a recording, press play and type a line.

## Ordinary days

| To | do |
|---|---|
| add an annotator, or give somebody a recording | `tools.accounts add`, then a line in `assignments.json`. No restart |
| see who is where | `/annotate/report` |
| help with a forgotten password | `tools.accounts passwd EMAIL` prints a new temporary one (or set up [mail](../README.md#shared-server-several-annotators-accounts), and they do it themselves) |
| let somebody go | `tools.accounts remove EMAIL`: signed out at once, their files stay |
| update the program | `sudo -u annotator git pull`, the `pip install` line of step 1, `sudo systemctl restart annotator` |

A restart signs everybody out. Nobody loses text: their page says so, keeps what they typed, and saves it once they have signed in again in
another tab.

**Back up** `/srv/recordings` (at least `transcript*`, `aligned/transcript*` and the `.history` folders), the pilot folder if you use one, and
`/srv/annotator`. The copies the annotator itself keeps are on the same disk.

## Bad days

| What people see | What it is, and what to do |
|---|---|
| "You are signed out …" | 12 hours are over, or the server was restarted. Sign in again in a new tab, come back to the page: it saves by itself |
| "This transcript was changed in another window" | The recording is open twice. **Download what is on this page** keeps the text of this window; then reload |
| "Nothing could be saved for a while" | The server or the network is away. Leave the page open; it goes on trying. Look at `systemctl status annotator` and the disk (`df -h`) |
| "The server cannot read its accounts" | `accounts.json` is damaged: `tools.accounts --state /srv/annotator/state recover` |
| "… exists but cannot be read" on opening a recording | The transcript file is damaged, for example after a power cut. Nothing is saved over it. `tools.annotate --recover`, below |
| A recording is missing from somebody's list | It is not assigned to them, or they spoke in it: see the report. If admins do not see it either, the server may not enter its folder: `journalctl -u annotator` says so |
| A speaker has no waveform, "… cannot be read" | The WAV is damaged or was copied half way: copy it again. The segments of that speaker are kept meanwhile |

**Getting earlier work back.** Besides the last three saves, the server keeps a state about every 20 minutes of work and one before a big
deletion: the newest 48 of them, and from before those the last one of each day, for four months.

```bash
cd /srv/annotator/app
sudo -u annotator .venv/bin/python -m tools.annotate /srv/recordings/<session> --annotator r1 --versions
sudo -u annotator .venv/bin/python -m tools.annotate /srv/recordings/<session> --annotator r1 --restore <one of them>
sudo -u annotator .venv/bin/python -m tools.annotate /srv/recordings/<session> --annotator r1 --recover     # only for a file that cannot be read
```

The present state is kept as a version too, so a wrong `--restore` can be undone. The person should reload the page afterwards.
