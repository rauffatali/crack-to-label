"""
Web-native collector endpoints.

Replaces desktop launcher dependency for the web Collector page by exposing:
  - API key status + save (per provider: google / mapillary / kartaview)
  - Street geocoding for start/end
  - Background collection job start + progress polling/ws
  - Works with Google Street View, Mapillary, and KartaView providers
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Response, WebSocket, WebSocketDisconnect

from ..schemas import (
    CollectorApiKeyRequest,
    CollectorApiKeyStatus,
    CollectorFocusRequest,
    CollectorFocusResponse,
    CollectorGeocodeRequest,
    CollectorGeocodeResponse,
    CollectorJobStatus,
    CollectorProvidersStatus,
    CollectorStartRequest,
    CollectorTestRequest,
    JobResponse,
    SuccessResponse,
)
from ..session import get_session

logger = logging.getLogger(__name__)

SPLIT_GROUP_SIZE = 4

router = APIRouter(prefix="/api/collector", tags=["collector"])
ws_router = APIRouter(tags=["collector-ws"])


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


# --- Env var mapping per provider ------------------------------------------

_ENV_VAR_BY_PROVIDER: dict[str, str] = {
    "google": "GOOGLE_MAPS_API_KEY",
    "mapillary": "MAPILLARY_ACCESS_TOKEN",
    "kartaview": "KARTAVIEW_ACCESS_TOKEN",
}


def _env_var_for(provider: str) -> str:
    key = (provider or "google").strip().lower()
    if key not in _ENV_VAR_BY_PROVIDER:
        raise HTTPException(status_code=400, detail=f"Unknown collector provider: {provider!r}")
    return _ENV_VAR_BY_PROVIDER[key]


_COLLECTOR_OK = True
try:
    from dotenv import load_dotenv
    from collector.api import get_last_street_view_error, get_street_view_image
    from collector.api.mapillary import (
        download_image_bytes as mapillary_download,
        get_last_mapillary_error,
        search_images_near_point as mapillary_search,
    )
    from collector.api.kartaview import (
        download_image_bytes as kartaview_download,
        get_last_kartaview_error,
        search_photos_near_point as kartaview_search,
    )
    from collector.config.config import SAVE_FORMAT
    from collector.utils.collection_utils import collect_road_images
    from collector.utils.geo_utils import GeocodingError, geocode_address
    from collector.utils.multi_provider_collection import (
        collect_from_kartaview,
        collect_from_mapillary,
    )
except Exception as exc:
    _COLLECTOR_OK = False
    _COLLECTOR_IMPORT_ERR = str(exc)
else:
    _COLLECTOR_IMPORT_ERR = ""


def _ensure_env_loaded() -> None:
    if not _COLLECTOR_OK:
        return
    env_path = _repo_root() / ".env"
    try:
        load_dotenv(dotenv_path=env_path, override=True)
    except Exception:
        pass


def _require_collector() -> None:
    if not _COLLECTOR_OK:
        raise HTTPException(
            status_code=500,
            detail=(
                "collector modules are not importable – "
                f"check dependencies/environment ({_COLLECTOR_IMPORT_ERR})."
            ),
        )


def _persist_api_key(provider: str, api_key: str) -> None:
    env_var = _env_var_for(provider)
    env_path = _repo_root() / ".env"
    lines = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    key_updated = False
    out = []
    for line in lines:
        if line.startswith(f"{env_var}="):
            out.append(f"{env_var}={api_key}")
            key_updated = True
        else:
            out.append(line)

    if not key_updated:
        out.append(f"{env_var}={api_key}")

    env_path.write_text("\n".join(out).rstrip("\n") + "\n", encoding="utf-8")


def _normalize_coords(lat: float, lon: float) -> Tuple[float, float]:
    return float(lat), float(lon)


def _compose_address(street: str, city: str, country: str) -> str:
    parts = [street.strip(), city.strip(), country.strip()]
    return ", ".join([p for p in parts if p])


def _compose_city_query(city: str, country: str) -> str:
    parts = [city.strip(), country.strip()]
    return ", ".join([p for p in parts if p])


def _midpoint(min_value: float, max_value: float) -> float:
    if float(min_value) == float(max_value):
        return float(min_value)
    return (float(min_value) + float(max_value)) / 2.0


@dataclass
class _OutputPathAllocator:
    dataset_path: Path
    has_splits: bool
    splits: list[str]
    split_dirs: dict[str, Path]
    split_weights: dict[str, float]
    split_generated_counts: dict[str, int]
    generated_total: int
    split_group_size: int
    active_split: Optional[str]
    active_split_remaining: int
    base_dir: Path
    target_dirs: list[Path]
    next_image_id: int
    images_added: int = 0
    collected_rel_paths: list[str] = field(default_factory=list)

    @staticmethod
    def build(dataset_path: Path) -> "_OutputPathAllocator":
        potential_splits = ["train", "val", "validation", "test"]
        split_dirs: dict[str, Path] = {}
        found_splits: list[str] = []

        for split in potential_splits:
            split_images = dataset_path / split / "images"
            if split_images.is_dir():
                found_splits.append(split)
                split_dirs[split] = split_images

        has_splits = len(found_splits) >= 2
        if has_splits:
            base_dir = dataset_path
            target_dirs = list(split_dirs.values())
        else:
            base_dir = dataset_path / "images"
            base_dir.mkdir(parents=True, exist_ok=True)
            target_dirs = [base_dir]

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm", ".webp"}
        regex = re.compile(r"^(\d+)(?:_c)?$")

        def _scan_image_dir(img_dir: Path) -> tuple[int, int]:
            count = 0
            max_numeric = 0
            if not img_dir.is_dir():
                return 0, 0
            for p in img_dir.iterdir():
                if not p.is_file():
                    continue
                if p.suffix.lower() not in image_exts:
                    continue
                count += 1
                m = regex.match(p.stem)
                if m:
                    max_numeric = max(max_numeric, int(m.group(1)))
            return count, max_numeric

        max_numeric_id = 0
        total_images = 0
        split_weights: dict[str, float] = {}
        split_generated_counts: dict[str, int] = {}

        if has_splits:
            split_existing_counts: dict[str, int] = {}
            for split in found_splits:
                count, max_num = _scan_image_dir(split_dirs[split])
                split_existing_counts[split] = count
                total_images += count
                max_numeric_id = max(max_numeric_id, max_num)

            total_split_images = sum(split_existing_counts.values())
            if total_split_images > 0:
                split_weights = {
                    split: float(split_existing_counts[split]) / float(total_split_images)
                    for split in found_splits
                }
            else:
                equal_weight = 1.0 / float(len(found_splits))
                split_weights = {split: equal_weight for split in found_splits}

            split_generated_counts = {split: 0 for split in found_splits}
        else:
            count, max_num = _scan_image_dir(base_dir)
            total_images = count
            max_numeric_id = max_num

        next_image_id = (max_numeric_id + 1) if max_numeric_id > 0 else (total_images + 1)

        return _OutputPathAllocator(
            dataset_path=dataset_path,
            has_splits=has_splits,
            splits=found_splits,
            split_dirs=split_dirs,
            split_weights=split_weights,
            split_generated_counts=split_generated_counts,
            generated_total=0,
            split_group_size=max(1, SPLIT_GROUP_SIZE),
            active_split=None,
            active_split_remaining=0,
            base_dir=base_dir,
            target_dirs=target_dirs,
            next_image_id=next_image_id,
            images_added=0,
        )

    def _pick_split(self) -> str:
        if not self.splits:
            raise RuntimeError("No split directories configured.")

        next_total = self.generated_total + 1
        best_split = self.splits[0]
        best_key = (-10**9, -10**9)

        for split in self.splits:
            weight = float(self.split_weights.get(split, 0.0))
            expected = weight * float(next_total)
            current = float(self.split_generated_counts.get(split, 0))
            deficit = expected - current
            key = (deficit, weight)
            if key > best_key:
                best_key = key
                best_split = split

        self.split_generated_counts[best_split] = int(self.split_generated_counts.get(best_split, 0)) + 1
        self.generated_total += 1
        return best_split

    def next_path(self, _base_filename: str) -> str:
        self.images_added += 1

        if self.has_splits:
            if not self.active_split or self.active_split_remaining <= 0:
                self.active_split = self._pick_split()
                self.active_split_remaining = self.split_group_size
            split = self.active_split
            self.active_split_remaining -= 1
            target_dir = self.split_dirs[split]
        else:
            target_dir = self.base_dir

        image_id = self.next_image_id
        self.next_image_id += 1
        filename = f"{image_id}_c.{SAVE_FORMAT}"
        final_path = target_dir / filename

        try:
            rel_path = final_path.relative_to(self.dataset_path).as_posix()
        except Exception:
            rel_path = filename
        self.collected_rel_paths.append(rel_path)

        return str(final_path)


# --- Background job runners ------------------------------------------------


def _run_collect_job(job_id: str, params: dict) -> None:
    session = get_session()
    provider = (params.get("provider") or "google").lower()

    def _update(**kwargs) -> None:
        session.update_collector_job(job_id, **kwargs)

    _update(
        progress=0.01,
        message=f"Starting {provider} collector…",
        done=False,
        error=None,
        images_added=0,
        collected_rel_paths=[],
        stop_requested=False,
        stopped=False,
    )

    dataset_path = Path(str(params["dataset_path"]))
    allocator = _OutputPathAllocator.build(dataset_path)

    def _should_stop() -> bool:
        job = session.get_collector_job(job_id)
        if not job:
            return False
        return bool(job.get("stop_requested", False))

    def _progress_cb(progress: float) -> None:
        if _should_stop():
            return
        pct = max(0.02, min(0.98, float(progress)))
        _update(
            progress=pct,
            message=f"Collecting ({provider})… {int(round(progress * 100))}%",
            images_added=allocator.images_added,
        )

    try:
        if provider == "google":
            result = collect_road_images(
                params["start_lat"],
                params["start_lon"],
                params["end_lat"],
                params["end_lon"],
                interval=params["interval"],
                pitch_min=params["pitch_min"],
                pitch_max=params["pitch_max"],
                fov_min=params["fov_min"],
                fov_max=params["fov_max"],
                heading_min=params["heading_min"],
                heading_max=params["heading_max"],
                image_width=params["image_width"],
                image_height=params["image_height"],
                scale=params["scale"],
                progress_callback=_progress_cb,
                output_path_callback=allocator.next_path,
                should_stop_callback=_should_stop,
            )
        elif provider == "mapillary":
            settings = params.get("mapillary") or {}
            token = os.getenv("MAPILLARY_ACCESS_TOKEN", "").strip()
            if not token:
                raise RuntimeError("MAPILLARY_ACCESS_TOKEN is missing.")
            result = collect_from_mapillary(
                access_token=token,
                start_lat=params["start_lat"],
                start_lon=params["start_lon"],
                end_lat=params["end_lat"],
                end_lon=params["end_lon"],
                interval=params["interval"],
                radius=float(settings.get("radius", 10.0) or 10.0),
                resolution=str(settings.get("resolution", "1024") or "1024"),
                is_pano=settings.get("is_pano"),
                start_captured_at=settings.get("start_captured_at"),
                end_captured_at=settings.get("end_captured_at"),
                max_images=int(settings.get("max_images", 0) or 0),
                progress_callback=_progress_cb,
                output_path_callback=allocator.next_path,
                should_stop_callback=_should_stop,
            )
        elif provider == "kartaview":
            settings = params.get("kartaview") or {}
            token = os.getenv("KARTAVIEW_ACCESS_TOKEN", "").strip() or None
            result = collect_from_kartaview(
                access_token=token,
                start_lat=params["start_lat"],
                start_lon=params["start_lon"],
                end_lat=params["end_lat"],
                end_lon=params["end_lon"],
                interval=params["interval"],
                radius=float(settings.get("radius", 25.0) or 25.0),
                resolution=str(settings.get("resolution", "large") or "large"),
                date=settings.get("date"),
                max_images=int(settings.get("max_images", 0) or 0),
                progress_callback=_progress_cb,
                output_path_callback=allocator.next_path,
                should_stop_callback=_should_stop,
            )
        else:
            raise RuntimeError(f"Unknown provider: {provider}")

        stopped = bool((result or {}).get("stopped", False)) if isinstance(result, dict) else False
        if stopped:
            _update(
                progress=1.0,
                message=f"Collection stopped by user. {allocator.images_added} image(s) added.",
                done=True,
                error=None,
                images_added=allocator.images_added,
                collected_rel_paths=list(allocator.collected_rel_paths),
                stopped=True,
            )
            return

        _update(
            progress=1.0,
            message=f"Collection complete. {allocator.images_added} new image(s) added.",
            done=True,
            error=None,
            images_added=allocator.images_added,
            collected_rel_paths=list(allocator.collected_rel_paths),
            stopped=False,
        )
    except Exception as exc:
        logger.exception("Collector job %s failed", job_id)
        _update(
            progress=1.0,
            message=f"Collection failed: {exc}",
            done=True,
            error=str(exc),
            images_added=allocator.images_added,
            collected_rel_paths=list(allocator.collected_rel_paths),
            stopped=False,
        )


# --- API-key management ----------------------------------------------------


@router.get("/api-key/status", response_model=CollectorApiKeyStatus)
def collector_api_key_status(
    provider: str = Query(default="google"),
) -> CollectorApiKeyStatus:
    _require_collector()
    _ensure_env_loaded()
    env_var = _env_var_for(provider)
    present = bool(os.getenv(env_var, "").strip())
    return CollectorApiKeyStatus(present=present)


@router.get("/providers/status", response_model=CollectorProvidersStatus)
def collector_providers_status() -> CollectorProvidersStatus:
    """Report API-key presence for every supported provider at once."""
    _require_collector()
    _ensure_env_loaded()
    return CollectorProvidersStatus(
        google=bool(os.getenv("GOOGLE_MAPS_API_KEY", "").strip()),
        mapillary=bool(os.getenv("MAPILLARY_ACCESS_TOKEN", "").strip()),
        kartaview=bool(os.getenv("KARTAVIEW_ACCESS_TOKEN", "").strip()),
    )


@router.post("/api-key", response_model=SuccessResponse)
def collector_set_api_key(body: CollectorApiKeyRequest) -> SuccessResponse:
    _require_collector()
    api_key = body.api_key.strip()
    provider = body.provider or "google"
    env_var = _env_var_for(provider)

    if not api_key:
        # Allow clearing a key (useful for KartaView which can be anonymous).
        try:
            _persist_api_key(provider, "")
            os.environ.pop(env_var, None)
            return SuccessResponse(success=True, message=f"{provider} API key cleared.")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to clear API key: {exc}") from exc

    try:
        _persist_api_key(provider, api_key)
        os.environ[env_var] = api_key
        return SuccessResponse(success=True, message=f"{provider} API key saved.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save API key: {exc}") from exc


# --- Geocoding / focus -----------------------------------------------------


@router.post("/geocode", response_model=CollectorGeocodeResponse)
def collector_geocode(body: CollectorGeocodeRequest) -> CollectorGeocodeResponse:
    _require_collector()

    start_addr = (body.start_address or "").strip() or _compose_address(body.start_street, body.city, body.country)
    end_addr = (body.end_address or "").strip() or _compose_address(body.end_street, body.city, body.country)

    if not start_addr or not end_addr:
        raise HTTPException(status_code=400, detail="Start and end addresses are required.")

    try:
        start = geocode_address(start_addr)
        end = geocode_address(end_addr)
    except GeocodingError as exc:
        raise HTTPException(status_code=400, detail=f"Geocoding failed: {exc}") from exc

    if not start or not end:
        raise HTTPException(status_code=400, detail="Could not resolve one or both addresses.")

    start_lat, start_lon = _normalize_coords(start[0], start[1])
    end_lat, end_lon = _normalize_coords(end[0], end[1])
    return CollectorGeocodeResponse(
        start_lat=start_lat,
        start_lon=start_lon,
        end_lat=end_lat,
        end_lon=end_lon,
    )


@router.post("/focus", response_model=CollectorFocusResponse)
def collector_focus(body: CollectorFocusRequest) -> CollectorFocusResponse:
    _require_collector()

    country = body.country.strip()
    city = body.city.strip()
    street = body.street.strip()
    address = (body.address or "").strip()

    if not (address or street or city or country):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of: address, street, city, or country.",
        )

    raw_candidates = []
    if address:
        raw_candidates.append(address)

    if street:
        combined_addr = _compose_address(street, city, country)
        if combined_addr:
            raw_candidates.append(combined_addr)
        if city:
            raw_candidates.append(f"{street}, {city}")
        if country:
            raw_candidates.append(f"{street}, {country}")
        raw_candidates.append(street)

    if city:
        combined_city = _compose_city_query(city, country)
        if combined_city:
            raw_candidates.append(combined_city)
            raw_candidates.append(f"{combined_city}, city center")
        raw_candidates.append(city)

    if country:
        raw_candidates.append(country)

    candidates = []
    seen = set()
    for query in raw_candidates:
        normalized = query.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(normalized)

    first_error: Optional[str] = None
    for query in candidates:
        try:
            coords = geocode_address(query)
        except GeocodingError as exc:
            if first_error is None:
                first_error = str(exc)
            continue

        if coords is None:
            continue

        lat, lon = _normalize_coords(coords[0], coords[1])
        return CollectorFocusResponse(lat=lat, lon=lon)

    extra = f" ({first_error})" if first_error else ""
    focus_label = address or street or _compose_city_query(city, country) or country
    raise HTTPException(status_code=400, detail=f"Could not focus map on '{focus_label}'.{extra}")


# --- Test-shot per provider -----------------------------------------------


def _google_test_shot(body: CollectorTestRequest) -> bytes:
    _ensure_env_loaded()
    api_key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GOOGLE_MAPS_API_KEY is missing. Set it in Collector page first.",
        )

    heading = int(round(_midpoint(body.heading_min, body.heading_max)))
    pitch = int(round(_midpoint(body.pitch_min, body.pitch_max)))
    fov = int(round(_midpoint(body.fov_min, body.fov_max)))

    image_data = get_street_view_image(
        body.lat,
        body.lon,
        pitch=pitch,
        fov=fov,
        heading=heading,
        width=body.image_width,
        height=body.image_height,
        scale=body.scale,
    )
    if not image_data:
        error_text = get_last_street_view_error() or "Street View request failed."
        raise HTTPException(status_code=400, detail=error_text)
    return image_data


def _mapillary_test_shot(body: CollectorTestRequest) -> bytes:
    _ensure_env_loaded()
    token = os.getenv("MAPILLARY_ACCESS_TOKEN", "").strip()
    if not token:
        raise HTTPException(
            status_code=400,
            detail="MAPILLARY_ACCESS_TOKEN is missing. Set it in Collector page first.",
        )
    settings = body.mapillary.model_dump() if body.mapillary else {}
    results = mapillary_search(
        lat=body.lat,
        lon=body.lon,
        access_token=token,
        radius=float(settings.get("radius", 10.0) or 10.0),
        resolution=str(settings.get("resolution", "1024") or "1024"),
        is_pano=settings.get("is_pano"),
        limit=5,
        start_captured_at=settings.get("start_captured_at"),
        end_captured_at=settings.get("end_captured_at"),
    )
    if not results:
        raise HTTPException(
            status_code=404,
            detail=get_last_mapillary_error() or "No Mapillary images found near this point.",
        )
    image_bytes: Optional[bytes] = None
    for candidate in results:
        image_bytes = mapillary_download(candidate.get("thumb_url") or "")
        if image_bytes:
            break
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail=get_last_mapillary_error() or "Mapillary image download failed.",
        )
    return image_bytes


def _kartaview_test_shot(body: CollectorTestRequest) -> bytes:
    _ensure_env_loaded()
    token = os.getenv("KARTAVIEW_ACCESS_TOKEN", "").strip() or None
    settings = body.kartaview.model_dump() if body.kartaview else {}
    results = kartaview_search(
        lat=body.lat,
        lon=body.lon,
        radius=float(settings.get("radius", 25.0) or 25.0),
        access_token=token,
        resolution=str(settings.get("resolution", "large") or "large"),
        limit=5,
        date=settings.get("date"),
    )
    if not results:
        raise HTTPException(
            status_code=404,
            detail=get_last_kartaview_error() or "No KartaView images found near this point.",
        )
    image_bytes: Optional[bytes] = None
    for candidate in results:
        image_bytes = kartaview_download(candidate.get("thumb_url") or "")
        if image_bytes:
            break
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail=get_last_kartaview_error() or "KartaView image download failed.",
        )
    return image_bytes


@router.post("/test-shot")
def collector_test_shot(body: CollectorTestRequest) -> Response:
    _require_collector()
    provider = (body.provider or "google").lower()
    if provider == "google":
        data = _google_test_shot(body)
    elif provider == "mapillary":
        data = _mapillary_test_shot(body)
    elif provider == "kartaview":
        data = _kartaview_test_shot(body)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider!r}")
    return Response(content=data, media_type="image/jpeg")


# --- Start / stop / status -------------------------------------------------


@router.post("/start", response_model=JobResponse)
def collector_start(body: CollectorStartRequest) -> JobResponse:
    _require_collector()
    _ensure_env_loaded()

    provider = (body.provider or "google").lower()
    if provider == "google":
        if not os.getenv("GOOGLE_MAPS_API_KEY", "").strip():
            raise HTTPException(
                status_code=400,
                detail="GOOGLE_MAPS_API_KEY is missing. Set it in Collector page first.",
            )
    elif provider == "mapillary":
        if not os.getenv("MAPILLARY_ACCESS_TOKEN", "").strip():
            raise HTTPException(
                status_code=400,
                detail="MAPILLARY_ACCESS_TOKEN is missing. Set it in Collector page first.",
            )
    elif provider == "kartaview":
        # Token is optional for KartaView (public imagery is readable).
        pass
    else:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider!r}")

    session = get_session()
    raw_path = (body.dataset_path or "").strip()
    if not raw_path and session.dataset_path is not None:
        raw_path = str(session.dataset_path)
    if not raw_path:
        raise HTTPException(status_code=400, detail="dataset_path is required (or load a dataset first).")

    dataset_path = Path(raw_path)
    if not dataset_path.exists() or not dataset_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Dataset path does not exist: {dataset_path}")

    params = body.model_dump()
    params["dataset_path"] = str(dataset_path)
    params["provider"] = provider

    job_id = uuid.uuid4().hex
    session.update_collector_job(
        job_id,
        progress=0.0,
        message="Queued…",
        done=False,
        error=None,
        images_added=0,
        collected_rel_paths=[],
        stop_requested=False,
        stopped=False,
    )

    thread = threading.Thread(
        target=_run_collect_job,
        args=(job_id, params),
        daemon=True,
        name=f"collector-job-{job_id[:8]}",
    )
    thread.start()

    return JobResponse(job_id=job_id)


@router.post("/stop/{job_id}", response_model=SuccessResponse)
def collector_stop(job_id: str) -> SuccessResponse:
    session = get_session()
    job = session.get_collector_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")

    if bool(job.get("done", False)):
        return SuccessResponse(success=True, message="Collector job already finished.")

    if session.request_collector_stop(job_id):
        return SuccessResponse(success=True, message="Stop requested. Collector will stop shortly.")

    return SuccessResponse(success=True, message="Collector job already stopping.")


@router.get("/status/{job_id}", response_model=CollectorJobStatus)
def collector_status(job_id: str) -> CollectorJobStatus:
    session = get_session()
    job = session.get_collector_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")

    return CollectorJobStatus(
        progress=float(job.get("progress", 0.0)),
        message=str(job.get("message", "")),
        done=bool(job.get("done", False)),
        error=job.get("error"),
        images_added=int(job.get("images_added", 0) or 0),
        stopped=bool(job.get("stopped", False)),
        collected_rel_paths=(list(job.get("collected_rel_paths", []) or []) if bool(job.get("done", False)) else []),
    )


@ws_router.websocket("/ws/collector/{job_id}")
async def ws_collector_progress(websocket: WebSocket, job_id: str) -> None:
    session = get_session()
    await websocket.accept()
    try:
        while True:
            job = session.get_collector_job(job_id)
            if not job:
                await websocket.send_json(
                    {
                        "progress": 1.0,
                        "message": "Unknown job_id.",
                        "done": True,
                        "error": "not_found",
                        "images_added": 0,
                        "stopped": False,
                        "collected_rel_paths": [],
                    }
                )
                await websocket.close()
                return

            payload = {
                "progress": float(job.get("progress", 0.0)),
                "message": str(job.get("message", "")),
                "done": bool(job.get("done", False)),
                "error": job.get("error"),
                "images_added": int(job.get("images_added", 0) or 0),
                "stopped": bool(job.get("stopped", False)),
                "collected_rel_paths": (list(job.get("collected_rel_paths", []) or []) if bool(job.get("done", False)) else []),
            }
            await websocket.send_json(payload)
            if payload["done"]:
                await websocket.close()
                return
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass
