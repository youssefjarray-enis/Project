# VisShop AI — Database Schema & Data Governance

## 1. Storage Architecture
VisShop AI uses an embedded SQLite database (`storage/visshop.db`) optimized for high-speed writes and concurrent operator access.

### Database Schema

#### `cameras`
| Column | Type | Description |
|---|---|---|
| `id` | TEXT PRIMARY KEY | Unique camera slug (e.g. `cam_aisle_1`) |
| `name` | TEXT | Human-readable camera label |
| `type` | TEXT | Source protocol (`usb`, `rtsp`, `file`, `ip`) |
| `source` | TEXT | Device index or RTSP URI |
| `resolution_w` | INTEGER | Frame width in pixels |
| `resolution_h` | INTEGER | Frame height in pixels |
| `target_fps` | INTEGER | Target capture frame rate |
| `enabled` | INTEGER | Boolean flag (1=active, 0=disabled) |

#### `events`
| Column | Type | Description |
|---|---|---|
| `id` | TEXT PRIMARY KEY | Formatted incident identifier (`EVT-<ts>-<hash>`) |
| `timestamp` | TIMESTAMP | ISO timestamp of detection |
| `camera_id` | TEXT | Source camera identifier |
| `tracking_id` | INTEGER | Non-biometric tracking ID |
| `behavior_category` | TEXT | Flagged concealment pattern |
| `confidence_score` | REAL | Smoothed inference confidence (0.0 to 1.0) |
| `bbox_x1..y2` | REAL | Bounding box coordinates of person |
| `snapshot_path` | TEXT | Local filesystem path to JPEG evidence snapshot |
| `status` | TEXT | Review status (`pending_review`, `acknowledged`, `verified_suspicious`, `false_alarm`, `resolved`) |
| `reviewer_notes` | TEXT | Operator audit comments |

#### `alert_status_history`
Maintains an immutable audit trail for every status transition, recording timestamp, previous status, updated status, operator notes, and acting entity.

---

## 2. Retention & Privacy Governance
- **Automated Purging:** Database entries and corresponding JPEG snapshot files older than the configured retention threshold (default: 30 days) are pruned via `db.cleanup_old_data()`.
- **Zero Facial Recognition:** Coordinates and snapshots preserve scene context solely for incident review; no biometric embeddings or identities are stored.
