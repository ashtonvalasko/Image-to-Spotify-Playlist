"""Read an image of a song list with Gemini and create a Spotify playlist."""

import argparse
import base64
from dataclasses import dataclass, field
import mimetypes
import os
from pathlib import Path
import sys
import tempfile
from typing import List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai._interactions_errors import APIConnectionError
from pydantic import BaseModel, Field
import spotipy
from spotipy.oauth2 import SpotifyOAuth

INLINE_IMAGE_MAX_BYTES = 4 * 1024 * 1024
SPOTIFY_BATCH_SIZE = 100
SPOTIFY_SCOPES = "playlist-modify-public playlist-modify-private"


class Song(BaseModel):
    """A single song extracted from an image."""

    title: str = Field(description="The song title.")
    artist: Optional[str] = Field(
        default=None,
        description="The primary artist or band name, if visible in the image.",
    )


class SongList(BaseModel):
    """Structured list of songs and suggested playlist title extracted from an image."""

    suggested_title: Optional[str] = Field(
        default=None,
        description=(
            "A concise playlist title derived from the image context "
            "(such as chart name and date, e.g., 'Billboard Alternative 11-27-2010')."
        ),
    )
    songs: List[Song] = Field(
        default_factory=list,
        description="All songs found in the image, in reading order.",
    )


@dataclass
class MatchedTrack:
    """A Spotify track matched from an extracted song."""

    source_song: Song
    name: str
    artists: str
    uri: str
    url: str
    album_art_url: Optional[str] = None


@dataclass
class PlaylistResult:
    """Result of creating a Spotify playlist from extracted songs."""

    playlist_id: Optional[str] = None
    playlist_url: Optional[str] = None
    playlist_name: str = ""
    public: bool = False
    matched_tracks: List[MatchedTrack] = field(default_factory=list)
    unmatched_songs: List[Song] = field(default_factory=list)


def guess_mime_type(image_path: Path) -> str:
    """Return the image MIME type or raise ValueError if unsupported."""
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if mime_type and mime_type.startswith("image/"):
        return mime_type
    raise ValueError(f"Unsupported or unknown image type for: {image_path}")


def _upload_image_part(
    client: genai.Client, image_bytes: bytes, mime_type: str
) -> dict:
    """Upload image bytes via the Gemini Files API and return an image input part."""
    suffix = mimetypes.guess_extension(mime_type) or ".img"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = Path(tmp.name)
    try:
        uploaded = client.files.upload(file=str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "type": "image",
        "uri": uploaded.uri,
        "mime_type": uploaded.mime_type or mime_type,
    }


def extract_songs_from_bytes(
    image_bytes: bytes,
    mime_type: str,
    model: str = "gemini-4-hydrogen",
) -> SongList:
    """Use Gemini to extract songs and a suggested playlist title from raw image bytes."""
    client = genai.Client()

    prompt = (
        "Extract every song listed in this image in reading order. "
        "For each song, return its title and the artist name if shown. "
        "Ignore track numbers, timestamps, or UI elements. "
        "Also generate a concise `suggested_title` from the context in the image "
        "(such as a chart name, playlist title, event, or date). "
        "If the image includes a 'week ending' date (e.g. 'Week ending November 27, 2010'), "
        "use the date itself in MM-DD-YYYY format without the words 'Week ending' "
        "(for example, 'Billboard Alternative' + 'Week ending November 27, 2010' -> "
        "'Billboard Alternative 11-27-2010'). If no title context is visible, leave "
        "`suggested_title` null."
    )

    response_format = {
        "type": "text",
        "mime_type": "application/json",
        "schema": SongList.model_json_schema(),
    }

    use_files_api = len(image_bytes) > INLINE_IMAGE_MAX_BYTES
    if use_files_api:
        image_part = _upload_image_part(client, image_bytes, mime_type)
    else:
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        image_part = {
            "type": "image",
            "data": encoded,
            "mime_type": mime_type,
        }

    try:
        interaction = client.interactions.create(
            model=model,
            input=[
                {"type": "text", "text": prompt},
                image_part,
            ],
            response_format=response_format,
        )
    except APIConnectionError:
        # Retry via Files API if an inline request or transient connection dropped.
        fallback_part = (
            image_part
            if use_files_api
            else _upload_image_part(client, image_bytes, mime_type)
        )
        interaction = client.interactions.create(
            model=model,
            input=[
                {"type": "text", "text": prompt},
                fallback_part,
            ],
            response_format=response_format,
        )

    if not interaction.output_text:
        return SongList()

    return SongList.model_validate_json(interaction.output_text)


def extract_songs_from_image(
    image_path: Path, model: str = "gemini-4-hydrogen"
) -> SongList:
    """Use Gemini to extract a structured list of songs from an image file."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    mime_type = guess_mime_type(image_path)
    return extract_songs_from_bytes(image_path.read_bytes(), mime_type, model=model)


def search_spotify_track(sp: spotipy.Spotify, song: Song) -> Optional[dict]:
    """Search Spotify for a track matching the extracted song."""
    queries = []
    if song.artist:
        queries.append(f"track:{song.title} artist:{song.artist}")
        queries.append(f"{song.title} {song.artist}")
    queries.append(song.title)

    for query in queries:
        results = sp.search(q=query, type="track", limit=1)
        items = results.get("tracks", {}).get("items", [])
        if items:
            return items[0]
    return None


def get_spotify_client() -> spotipy.Spotify:
    """Return an authenticated Spotipy client."""
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(scope=SPOTIFY_SCOPES),
        requests_timeout=10,
        retries=2,
    )


def match_song_in_spotify(sp: spotipy.Spotify, song: Song) -> Optional[MatchedTrack]:
    """Search Spotify for a song and return a MatchedTrack if found."""
    track = search_spotify_track(sp, song)
    if not track:
        return None
    artists = ", ".join(a["name"] for a in track.get("artists", []))
    images = track.get("album", {}).get("images", [])
    album_art_url = images[-1]["url"] if images else None
    return MatchedTrack(
        source_song=song,
        name=track["name"],
        artists=artists,
        uri=track["uri"],
        url=track.get("external_urls", {}).get("spotify", ""),
        album_art_url=album_art_url,
    )


def create_playlist_from_matches(
    sp: spotipy.Spotify,
    matched_tracks: List[MatchedTrack],
    unmatched_songs: List[Song],
    playlist_name: str,
    description: str,
    public: bool,
) -> PlaylistResult:
    """Create a Spotify playlist from pre-matched tracks."""
    result = PlaylistResult(
        playlist_name=playlist_name,
        public=public,
        matched_tracks=matched_tracks,
        unmatched_songs=unmatched_songs,
    )

    if not matched_tracks:
        return result

    playlist = sp._post(
        "me/playlists",
        payload={
            "name": playlist_name,
            "public": public,
            "description": description,
        },
    )

    uris = [t.uri for t in matched_tracks]
    for i in range(0, len(uris), SPOTIFY_BATCH_SIZE):
        sp._post(
            f"playlists/{playlist['id']}/items",
            payload={"uris": uris[i : i + SPOTIFY_BATCH_SIZE]},
        )

    result.playlist_id = playlist["id"]
    result.playlist_url = playlist.get("external_urls", {}).get("spotify", "")
    return result


def create_spotify_playlist(
    songs: List[Song],
    playlist_name: str,
    description: str,
    public: bool,
) -> PlaylistResult:
    """Authenticate with Spotify, match songs, and create a playlist."""
    sp = get_spotify_client()

    matched_tracks: List[MatchedTrack] = []
    unmatched_songs: List[Song] = []

    for song in songs:
        match = match_song_in_spotify(sp, song)
        if match:
            matched_tracks.append(match)
        else:
            unmatched_songs.append(song)

    return create_playlist_from_matches(
        sp=sp,
        matched_tracks=matched_tracks,
        unmatched_songs=unmatched_songs,
        playlist_name=playlist_name,
        description=description,
        public=public,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read an image of a song list and create a Spotify playlist."
    )
    parser.add_argument("image", type=Path, help="Path to the image file.")
    parser.add_argument(
        "--name",
        default=None,
        help="Name of the Spotify playlist to create (defaults to title inferred from image).",
    )
    parser.add_argument(
        "--description",
        default="Created from an image using Gemini and Spotipy.",
        help="Description for the Spotify playlist.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the created playlist public (default is private).",
    )
    parser.add_argument(
        "--model",
        default="gemini-4-hydrogen",
        help="Gemini model to use for reading the image.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract songs from the image without creating a Spotify playlist.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY is not set.", file=sys.stderr)
        return 1

    print(f"Reading songs from {args.image}...")
    extracted = extract_songs_from_image(args.image, model=args.model)
    songs = extracted.songs

    if not songs:
        print("No songs were detected in the image.")
        return 1

    playlist_name = args.name or extracted.suggested_title or "Playlist from Image"
    print(f"\nSuggested title: {playlist_name}")
    print(f"Detected {len(songs)} song(s):")
    for idx, song in enumerate(songs, start=1):
        artist_part = f" — {song.artist}" if song.artist else ""
        print(f"  {idx}. {song.title}{artist_part}")

    if args.dry_run:
        print("\nDry run complete; skipping Spotify playlist creation.")
        return 0

    required_spotify_vars = (
        "SPOTIPY_CLIENT_ID",
        "SPOTIPY_CLIENT_SECRET",
        "SPOTIPY_REDIRECT_URI",
    )
    missing = [var for var in required_spotify_vars if not os.getenv(var)]
    if missing:
        print(
            f"Error: Missing Spotify environment variable(s): {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    print("\nSearching Spotify and creating playlist...")
    result = create_spotify_playlist(
        songs=songs,
        playlist_name=playlist_name,
        description=args.description,
        public=args.public,
    )

    for track in result.matched_tracks:
        print(f"  [MATCH] {track.source_song.title} -> {track.name} by {track.artists}")
    for song in result.unmatched_songs:
        label = f"{song.title} - {song.artist}" if song.artist else song.title
        print(f"  [MISS]  {label}")

    if not result.playlist_id:
        print("\nNo matching tracks found on Spotify. Playlist was not created.")
        return 1

    print(
        f"\nCreated playlist '{result.playlist_name}' "
        f"with {len(result.matched_tracks)} track(s)."
    )
    if result.playlist_url:
        print(f"Playlist URL: {result.playlist_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
