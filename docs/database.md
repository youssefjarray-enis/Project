# VisShop AI — Database Schema & Data Governance

## 1. Storage Architecture
VisShop AI uses an embedded SQLite database (`storage/visshop.db`, schema in [database/schema.sql](../database/schema.sql)) managed by the thread-safe `DatabaseManager` in [database/database.py](../database/database.py) using `threading.Lock()` and `PRAGMA foreign_keys = ON`.

### Database Schema

#### `cameras`
| Column | Type | Description |
|---|---|---|
| `id` | TEXT PRIMARY KEY | Unique camera slug (e.g. `cam_default_0`, `cam_video_file`) |
| `name` | TEXT NOT NULL | Human-readable camera label |
| `type` | TEXT NOT NULL | Source protocol (`usb`, `file`, `rtsp`, `ip`, or `auto_discovered`) |
| `source` | TEXT NOT NULL | Device index, file path, or stream URI |
| `resolution_w` | INTEGER | Frame width in pixels (default `1280`) |
| `resolution_h` | INTEGER | Frame height in pixels (default `720`) |
| `target_fps` | INTEGER | Target capture frame rate (default `25`) |
| `enabled` | INTEGER | Boolean flag (`1`=active, `0`=disabled) |
| `created_at` | TIMESTAMP | Record creation timestamp |
| `updated_at` | TIMESTAMP | Last update timestamp |

#### `events`
| Column | Type | Description |
|---|---|---|
| `id` | TEXT PRIMARY KEY | Formatted incident identifier (`EVT-<ts>-<hash>`) |
| `timestamp` | TIMESTAMP | Timestamp of detection |
| `camera_id` | TEXT NOT NULL | Foreign key referencing `cameras(id)` |
| `tracking_id` | INTEGER NOT NULL | Non-biometric DeepSORT tracking ID |
| `behavior_category` | TEXT NOT NULL | `pocket_concealment`, `under_clothing_concealment`, or `backpack_concealment` |
| `confidence_score` | REAL NOT NULL | Smoothed inference confidence (`0.0` to `1.0`) |
| `bbox_x1..y2` | REAL | Person bounding box coordinates at alert time |
| `snapshot_path` | TEXT | Local filesystem path to annotated JPEG evidence snapshot |
| `status` | TEXT | Review status (`pending_review`, `acknowledged`, `verified_suspicious`, `false_alarm`, `resolved`) |
| `reviewer_notes` | TEXT | Operator audit comments or concealed-object summary |
| `created_at` | TIMESTAMP | Record creation timestamp |
| `updated_at` | TIMESTAMP | Last update timestamp |

#### `event_snapshots`
| Column | Type | Description |
|---|---|---|
| `id` | TEXT PRIMARY KEY | Snapshot identifier |
| `event_id` | TEXT NOT NULL | Foreign key referencing `events(id)` (`ON DELETE CASCADE`) |
| `file_path` | TEXT NOT NULL | Path to snapshot file on disk |
| `file_size_bytes` | INTEGER | Snapshot size in bytes (default `0`) |
| `mime_type` | TEXT | Media type (default `image/jpeg`) |
| `captured_at` | TIMESTAMP | Capture timestamp |

#### `system_settings`
| Column | Type | Description |
|---|---|---|
| `key` | TEXT PRIMARY KEY | Configuration setting key |
| `value_json` | TEXT NOT NULL | JSON-serialized setting value |
| `updated_at` | TIMESTAMP | Last update timestamp |

#### `alert_status_history`
Maintains an immutable audit trail (`id`, `event_id`, `old_status`, `new_status`, `changed_by`, `notes`, `changed_at`) for every event creation and operator status transition (`ON DELETE CASCADE` on `events`).

#### Indexes
- `idx_events_timestamp` on `events(timestamp)`
- `idx_events_status` on `events(status)`
- `idx_events_behavior` on `events(behavior_category)`
- `idx_events_camera` on `events(camera_id)`

---

## 2. Database Operations (`DatabaseManager`)
- **Cameras:** `insert_or_update_camera()`, `get_cameras(enabled_only=False)`, `delete_camera()`
- **Events & Audit:** `log_event()` (automatically registers unknown `camera_id` values as `auto_discovered` and appends the initial `alert_status_history` entry), `update_event_status()`, `get_events()`, `get_event_statistics()`
- **Retention:** `cleanup_old_data(retention_days=30)` deletes old `event_snapshots` files and purges `events` older than the cutoff.

---

## 3. Retention & Privacy Governance
- **Automated Purging:** Database entries and corresponding JPEG snapshot files older than the configured retention threshold (`storage.retention_days: 30` in `config/settings.yaml`) are pruned via `DatabaseManager.cleanup_old_data()`.
- **Zero Facial Recognition:** Coordinates and snapshots preserve scene context solely for incident review; no biometric embeddings or identities are stored.
