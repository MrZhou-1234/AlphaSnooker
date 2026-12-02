# Replay tools

Start the local server from the repository root:

```bash
python tools/replay_server.py tools/frame_0002.json
```

The server opens the viewer and serves the browser assets and replay API. Use
the viewer to choose another recording, or pass its path to the command.
On Windows, `launch_replay.cmd` opens the bundled example by default and accepts
a recording path or the server's command-line options.
