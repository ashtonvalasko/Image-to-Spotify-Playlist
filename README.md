# Image to Spotify Playlist

Reads an image of a song list using Gemini (`google-genai`) and creates a Spotify playlist using `spotipy`, with both a CLI (`main.py`) and a Streamlit UI (`app.py`).

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your credentials:
   - `GEMINI_API_KEY`: From Google AI Studio.
   - `SPOTIPY_CLIENT_ID`, `SPOTIPY_CLIENT_SECRET`, `SPOTIPY_REDIRECT_URI`: From your Spotify Developer Dashboard app (add `http://127.0.0.1:8888/callback` as a Redirect URI).

## Streamlit UI

Launch the single-window web interface (no Spotify Premium required):
```bash
streamlit run app.py
```

Upload an image of a song list, extract the tracks with Gemini, create the Spotify playlist, and view it directly in the window via either the **Spotify Embed Player** tab or the **Custom Track List** tab.

## CLI Usage

Preview extracted songs without creating a playlist:
```bash
python main.py path/to/song_list.png --dry-run
```

Create a private Spotify playlist:
```bash
python main.py path/to/song_list.png --name "Road Trip Mix"
```

Create a public Spotify playlist:
```bash
python main.py path/to/song_list.png --name "Road Trip Mix" --public
```
