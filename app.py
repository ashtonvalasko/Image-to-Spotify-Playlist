"""Streamlit UI for creating a Spotify playlist from an uploaded song-list image."""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components

from main import (
    MatchedTrack,
    PlaylistResult,
    Song,
    create_playlist_from_matches,
    extract_songs_from_bytes,
    get_spotify_client,
    match_song_in_spotify,
)

load_dotenv()

LOG_PATH = Path(__file__).with_name("app.log")
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Image to Spotify Playlist",
    page_icon="🎵",
    layout="wide",
)

st.title("Image to Spotify Playlist")
st.caption(
    "Upload a photo or screenshot of a song list. Gemini extracts the tracks and "
    "Spotipy builds your playlist—no Spotify Premium required."
)

if "pending_playlist_name" in st.session_state:
    st.session_state["playlist_name"] = st.session_state.pop("pending_playlist_name")
elif "playlist_name" not in st.session_state:
    st.session_state["playlist_name"] = "Playlist from Image"
if "spotify_match_cache" not in st.session_state:
    st.session_state["spotify_match_cache"] = {}


def missing_env_vars(keys: List[str]) -> List[str]:
    """Return any required environment variable names that are unset."""
    return [key for key in keys if not os.getenv(key)]


def _toggle_all_tracks() -> None:
    """Sync all individual track checkboxes with the Select all checkbox."""
    checked = st.session_state.get("select_all_tracks", True)
    count = st.session_state.get("track_count", 0)
    for idx in range(count):
        st.session_state[f"track_selected_{idx}"] = checked


def _sync_select_all() -> None:
    """Update the Select all checkbox when an individual track checkbox changes."""
    count = st.session_state.get("track_count", 0)
    st.session_state["select_all_tracks"] = count > 0 and all(
        st.session_state.get(f"track_selected_{idx}", False) for idx in range(count)
    )


def _get_cached_spotify_client():
    """Return a Spotipy client stored in session state."""
    if "spotify_client" not in st.session_state:
        st.session_state["spotify_client"] = get_spotify_client()
    return st.session_state["spotify_client"]


def _verify_track_cached(title: str, artist: str) -> Optional[MatchedTrack]:
    """Look up a track on Spotify, caching by (title, artist) so edits re-verify."""
    clean_title = title.strip()
    clean_artist = artist.strip()
    if not clean_title:
        return None

    cache: Dict[Tuple[str, str], Optional[MatchedTrack]] = st.session_state[
        "spotify_match_cache"
    ]
    key = (clean_title.lower(), clean_artist.lower())
    if key not in cache:
        sp = _get_cached_spotify_client()
        cache[key] = match_song_in_spotify(
            sp, Song(title=clean_title, artist=clean_artist or None)
        )
    return cache[key]


def _init_track_editor_state(songs: List[Song], suggested_title: Optional[str]) -> None:
    """Populate session state for the extracted songs and auto-generated title."""
    old_count = st.session_state.get("track_count", 0)
    for idx in range(old_count):
        st.session_state.pop(f"track_selected_{idx}", None)
        st.session_state.pop(f"track_title_{idx}", None)
        st.session_state.pop(f"track_artist_{idx}", None)

    st.session_state["extracted_songs"] = songs
    st.session_state["track_count"] = len(songs)
    st.session_state["select_all_tracks"] = True
    for idx, song in enumerate(songs):
        st.session_state[f"track_selected_{idx}"] = True
        st.session_state[f"track_title_{idx}"] = song.title
        st.session_state[f"track_artist_{idx}"] = song.artist or ""

    st.session_state["pending_playlist_name"] = suggested_title or "Playlist from Image"
    st.session_state.pop("playlist_result", None)


with st.sidebar:
    st.header("Playlist Settings")
    playlist_name = st.text_input("Playlist Name", key="playlist_name")
    playlist_description = st.text_area(
        "Description",
        value="Created from an image using Gemini and Spotipy.",
    )
    is_public = st.toggle(
        "Public Playlist",
        value=True,
        help="Public playlists can be previewed directly in the Spotify Embed player below.",
    )
    model_name = st.selectbox(
        "Gemini Model",
        options=[
            "gemini-4-hydrogen",
            "gemini-4-argon",
            "gemini-4-neon",
            "gemini-3.5-flash-lite",
        ],
        index=0,
    )

    st.divider()
    st.subheader("Environment Status")
    gemini_missing = missing_env_vars(["GEMINI_API_KEY"])
    spotify_missing = missing_env_vars(
        ["SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET", "SPOTIPY_REDIRECT_URI"]
    )
    if gemini_missing:
        st.error(f"Missing: {', '.join(gemini_missing)}")
    else:
        st.success("Gemini API key configured")

    if spotify_missing:
        st.warning(f"Missing Spotify vars: {', '.join(spotify_missing)}")
    else:
        st.success("Spotify credentials configured")


uploaded_file = st.file_uploader(
    "Upload an image of a song list",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    mime_type = uploaded_file.type or "image/jpeg"

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("Uploaded Image")
        st.image(image_bytes, width="stretch")

        if st.button("1. Extract Songs from Image", type="primary", width="stretch"):
            if gemini_missing:
                st.error("Set GEMINI_API_KEY in your .env file before extracting songs.")
            else:
                try:
                    logger.info("Starting Gemini extraction (%s bytes, %s)", len(image_bytes), mime_type)
                    with st.spinner("Reading song list with Gemini..."):
                        extracted = extract_songs_from_bytes(
                            image_bytes=image_bytes,
                            mime_type=mime_type,
                            model=model_name,
                        )
                    logger.info(
                        "Extracted %d songs (suggested_title=%r)",
                        len(extracted.songs),
                        extracted.suggested_title,
                    )
                    _init_track_editor_state(
                        songs=extracted.songs,
                        suggested_title=extracted.suggested_title,
                    )
                    if not spotify_missing and extracted.songs:
                        progress = st.progress(0, text="Verifying tracks in Spotify...")
                        total = len(extracted.songs)
                        for idx, song in enumerate(extracted.songs, start=1):
                            progress.progress(
                                idx / total,
                                text=f"Verifying tracks in Spotify ({idx}/{total}): {song.title}",
                            )
                            _verify_track_cached(song.title, song.artist or "")
                        progress.empty()
                    st.rerun()
                except Exception as exc:
                    logger.exception("Failed to extract songs")
                    st.error(f"Failed to extract songs: {exc}")

    with col_right:
        track_count = st.session_state.get("track_count", 0)
        if track_count > 0:
            st.subheader(f"Detected Songs ({track_count})")
            st.checkbox(
                "Select all",
                key="select_all_tracks",
                on_change=_toggle_all_tracks,
            )

            if spotify_missing:
                st.info("Configure Spotify credentials in .env to verify track matches.")

            hdr_chk, hdr_status, hdr_title, hdr_artist = st.columns([0.5, 0.5, 3, 2.5])
            hdr_status.caption("Match")
            hdr_title.caption("Track Title (editable)")
            hdr_artist.caption("Artist (editable)")

            row_matches: Dict[int, Optional[MatchedTrack]] = {}
            spotify_verify_error: Optional[str] = None

            for idx in range(track_count):
                c_chk, c_status, c_title, c_artist = st.columns([0.5, 0.5, 3, 2.5])
                with c_chk:
                    st.checkbox(
                        f"Select track {idx + 1}",
                        key=f"track_selected_{idx}",
                        on_change=_sync_select_all,
                        label_visibility="collapsed",
                    )
                with c_title:
                    title_val = st.text_input(
                        f"Title {idx + 1}",
                        key=f"track_title_{idx}",
                        label_visibility="collapsed",
                    )
                with c_artist:
                    artist_val = st.text_input(
                        f"Artist {idx + 1}",
                        key=f"track_artist_{idx}",
                        placeholder="Artist (optional)",
                        label_visibility="collapsed",
                    )

                match: Optional[MatchedTrack] = None
                if not spotify_missing and title_val.strip():
                    try:
                        match = _verify_track_cached(title_val, artist_val)
                    except Exception as exc:
                        spotify_verify_error = str(exc)
                row_matches[idx] = match

                with c_status:
                    if spotify_missing or not title_val.strip():
                        st.markdown("—")
                    elif match is not None:
                        st.markdown(
                            "✅",
                            help=f"Found on Spotify: {match.name} — {match.artists}",
                        )
                    else:
                        st.markdown("❌", help="Not found on Spotify")

            if spotify_verify_error:
                st.warning(f"Spotify verification error: {spotify_verify_error}")

            selected_indices = [
                idx
                for idx in range(track_count)
                if st.session_state.get(f"track_selected_{idx}", False)
                and st.session_state.get(f"track_title_{idx}", "").strip()
            ]

            if st.button(
                f"2. Create Spotify Playlist ({len(selected_indices)} selected)",
                type="primary",
                width="stretch",
            ):
                if not selected_indices:
                    st.warning("Select at least one track with a title to create a playlist.")
                elif spotify_missing:
                    st.error(
                        "Set SPOTIPY_CLIENT_ID, SPOTIPY_CLIENT_SECRET, and "
                        "SPOTIPY_REDIRECT_URI in your .env file."
                    )
                else:
                    try:
                        matched_to_add: List[MatchedTrack] = []
                        unmatched_selected: List[Song] = []
                        for idx in selected_indices:
                            title_val = st.session_state.get(f"track_title_{idx}", "").strip()
                            artist_val = (
                                st.session_state.get(f"track_artist_{idx}", "").strip() or None
                            )
                            match = row_matches.get(idx)
                            if match is None:
                                match = _verify_track_cached(title_val, artist_val or "")
                            if match is not None:
                                matched_to_add.append(match)
                            else:
                                unmatched_selected.append(
                                    Song(title=title_val, artist=artist_val)
                                )

                        with st.spinner("Creating Spotify playlist..."):
                            sp = _get_cached_spotify_client()
                            result = create_playlist_from_matches(
                                sp=sp,
                                matched_tracks=matched_to_add,
                                unmatched_songs=unmatched_selected,
                                playlist_name=playlist_name.strip() or "Playlist from Image",
                                description=playlist_description,
                                public=is_public,
                            )
                        st.session_state["playlist_result"] = result
                    except Exception as exc:
                        st.error(f"Failed to create Spotify playlist: {exc}")
        else:
            st.info("Click **1. Extract Songs from Image** to detect songs.")

    result: PlaylistResult | None = st.session_state.get("playlist_result")
    if result is not None:
        st.divider()
        if not result.playlist_id:
            st.warning("No matching tracks were found on Spotify. Playlist was not created.")
        else:
            st.success(
                f"Created playlist **{result.playlist_name}** with "
                f"{len(result.matched_tracks)} track(s)."
            )
            if result.playlist_url:
                st.link_button("Open Playlist in Spotify", result.playlist_url)

            tab_embed, tab_list = st.tabs(["Spotify Embed Player", "Custom Track List"])

            with tab_embed:
                if not result.public:
                    st.info(
                        "This playlist is private. Spotify's embed player may not load "
                        "private playlists; use the Custom Track List tab or toggle Public Playlist."
                    )
                embed_url = f"https://open.spotify.com/embed/playlist/{result.playlist_id}"
                components.iframe(embed_url, height=420)

            with tab_list:
                for track in result.matched_tracks:
                    row_img, row_info, row_link = st.columns([1, 6, 2])
                    with row_img:
                        if track.album_art_url:
                            st.image(track.album_art_url, width=56)
                    with row_info:
                        st.markdown(f"**{track.name}**  \n{track.artists}")
                    with row_link:
                        if track.url:
                            st.link_button("Open", track.url)

            if result.unmatched_songs:
                with st.expander(f"Unmatched songs ({len(result.unmatched_songs)})"):
                    for song in result.unmatched_songs:
                        artist_text = f" — {song.artist}" if song.artist else ""
                        st.write(f"- {song.title}{artist_text}")
