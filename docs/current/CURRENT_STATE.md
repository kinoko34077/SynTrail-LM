# 現在の実装状態

最終確認: 2026-10-04 (Issue #16 semantic snapshot validation verified)
crate version: 0.5.0  
integration tests: 185 (+ 248 unit tests = 433 total)

---

## コアモデル — 実装済

- Unicode Primitive (stable ID)
- u32 tagged UnitId
- Recursive binary Chunk (left/right)
- Merge candidate (count-based)
- Usage/Tier (T0/T1/T2)
- HOT/SLEEP 論理状態
- PredictionStore (Route)
- AssociationStore (Top-K, Adjacency相当)
- Feedback / Avoidance (Context-dependent)
- **Frozen generation** (with Trace, TURN_BOUNDARY/SEQUENCE_END分離, cycle detection, no-progress stagnation) ← Phase D (P0/§7/§12)
- **EOS turn learning** (session.turn(): expose_with_turn_boundary + returns emitted_text)
- **Representation preferred fallback** (pick_next_unit: RepresentationStore.preferred() before lineage)
- **Cycle fallback chain** (Recall → Generalize → stop, instead of immediate break)
- Frozen Eval (evaluate_frozen, evaluate_sample_frozen): evaluation borrows the existing primitive vocabulary and assigns only unknown IDs locally (#28).
- GenerationState stagnation/surface-repetition checks: third-distinct detection and direct deque range comparison replace the temporary full set and copied vector (#30).
- History DB (SQLite)
- Snapshot (JSON / SQLite)
- **Representation Lineage** (RepresentationStore, preference_score, predecessor_of) ← Phase B
- **Experience / Replay 分離** (expose_external vs replay; external_route_evidence分離) ← Phase C
- **Factorization Pressure** (merge_right_reuse; net_gain = count - FACTORIZATION_SCALE*(reuse-1)) ← Phase E (§27修正)
- **TransformKind** (EquivalentView/Mapping/Inverse/Composed; conditional merge_identities) ← Phase F (§17修正)
- **Route Source Index** (source_index in PredictionStore, O(N)→O(K)) ← Phase 5
- **Top-1 route selection**: scans the existing source index without a candidate Vec or full sort for ordered scores, retaining first-insertion ties and the previous ranking fallback for NaN. Full-ranking/Top-K APIs are unchanged.
- **Segmentation O(L log L)** (priority queue + doubly-linked slots) ← Phase 6
- **Unified Relation Core** (RelationStore: Route/Adjacency/DerivedFrom) ← Phase 7
- **HOT/SLEEP 物理分離** (hot_pair_to_id Recognition index) ← Phase 8
- **Lazy Decay** (s = s * λ^Δt + reward) ← Phase 9
- **Cross-View Identity** (Union-Find merge_identities, canonical, persistence) ← Phase 11
- **Transform / Inverse / Composition** (TransformStore) ← Phase 12
- **Micro-ISA** (14 opcodes, Vm, register file) ← Phase 13
- **Physical Core / Overlay 分離** (CoreView) ← Phase 14
- **Flat Arrays / Arena Index** (Vec<PredictionEdge> + edge_index + source_index<usize>) ← Phase 15
- **Binary Persistence** (save_binary/load_binary; save_auto/load_auto) ← Phase 16
- **Fixed Point / Packing** (f32 in DTOs) ← Phase 17
- **Variable-bit ID codec** (LEB128 + delta encoding in codec.rs) ← Phase 18 (**codec.rs exists; NOT yet connected to binary snapshot — see P5 残課題**)
- **Generalization / Novel Search** (generalize() + novel_candidates()) ← Phase 20
- **Chat GUI** (eframe/egui; DocumentState dirty tracking, New Model / New Conversation)
- **Adaptive Trainer** (S/M/L/XL block, 4→8→16→32 repeat, Pause/Resume/Stop/ErrorPaused)
- **DocumentState** (path + dirty flag; wired into AppHandle; save_model errors on no-path)
- **.stm binary dispatch** (save_model_file / load_model_file)
- **RelationStore derived** (rebuild_relations() on load; not persisted) ← §26
- **Content→Identity direct index** (unit_to_identity HashMap, O(1) UnitId→IdentityId) ← §7
- **Generalization real tests** (GEN-01..04: no direct edge, association bridge path) ← §48
- **Desktop dialogs SSOT** (desktop::dialogs — all dialog calls unified, §35)
- **Trainer Dirty Guard** (model_dirty, Save/Discard/Cancel before New/Open) ← §41
- **TrainerMenu / OpenDataset** (trainer-specific native menu, FileCommand::OpenDataset) ← §39
- **Native Menu as primary File UI** (toolbar file buttons hidden on Windows) ← §38
- **Storage Profiler** (`inspect --storage`: per-section sizes, Zstd ratios, timing) ← §1/§2
- **STM as default format** (CLI default model.stm; save dialog STM-first) ← §5/§6
- **CLI extension-aware dispatch** (load_model_file/save_model_file used everywhere) ← §7
- **Streaming saves** (BufWriter + serde_json::to_writer / bincode::serialize_into) ← §9/§10
- **STM container format** (STM1 header + Zstd compression; backward compat) ← §11/§12
- **Lineage deduplication removed** (lineage_entries=[] in new saves; reconstructed from chunks) ← §19
- **Source-grouped Prediction/Association storage** (context/source once per group) ← §25/§26
- **SQLite BLOB snapshots** (bincode BLOB in blob_data column; legacy JSON fallback) ← §8
- **STM v2: varint bincode** (STM container v2; bincode DefaultOptions varint_encoding) ← §27
- **Tick delta encoding** (last_used/last_used_tick as u32 delta from model.tick) ← §28
- **STM v3: packed UnitId + implicit IDs** (UnitIdDto = varint u32, no chunk.id/rep_id) ← §16/§17
- **Streaming STM save** (Encoder → BufWriter; seek-patch payload_len; no intermediate Vec) ← §9/§10
- **Streaming STM load** (BufReader → header → Decoder → deserialize_from; no full-file read) ← §11
- **Model-load resource envelope** (JSON / STM v1-v4 / legacy raw bincode / SQLite snapshot: serialized input 1 GiB; bincode/STM decoded-byte budget 1 GiB; all formatsにcollection limits; SQLite byte-length preflight; rejection preserves active model) ← §12/§13 / Issue #10
- **Semantic snapshot validation** (JSON / STM v1-v4 / legacy raw bincode / SQLite snapshot: Primitive/Chunk/UnitId addressability, View/Lineage/Representation/Transform references, rooted Identity Union-Find; rejection preserves active model + DocumentState) ← Issue #16
- **Bulk decompression buffer remains removed** (limits are acceptance budgets; Zstd decode stays streaming) ← §12/§13
- **Lossless tick delta** (delta fields u32→u64 varint; STM_VERSION 3→4; v3_compat module) ← §14

---

## コアモデル — 未実装 / 残課題

| 優先 | 内容 |
|------|------|
| P2 | Phase G: RelationStore canonical化 (方針A/B選択, §18) |
| P3 | Phase H: MemoryBudgetConfig, Global Active Budget (§19-§20) |
| P4 | Phase I: Core/Overlay physical split final |
| ~~P4~~ | Phase J: Generalization real unseen tests (GEN-01..04) — ✅ §48 |
| P4 | Phase A残: docs/spec §64 8ファイル構成 + §65 template |
| ~~P5~~ | save_auto/load_auto が通常save経路に未統合 — ✅ §7 (load_model_file/save_model_file で統合済) |
| P5 | codec.rs が binary snapshot に未接続 |

---

## Desktop UI / GUI — 既知の問題

### Trainer (✅ P0 修正済)

| 優先 | 箇所 | 問題 | 状態 |
|------|------|------|------|
| ~~P0~~ | `worker_main` / `do_save()` | save errorを握り潰し (§110) | ✅ UI-4 |
| ~~P0~~ | `save_and_exit()` | fingerprint未更新 (§112) | ✅ UI-4 |
| ~~P0~~ | `update()` D&D | Running中にstate上書き (§108) | ✅ UI-4 |
| ~~P1~~ | Resume ボタン | 既存workerへのResume経路なし (§107) | ✅ UI-4 |
| ~~P1~~ | Path TextEdit | model_path / dataset_path がTextEdit可能だが loaded_model と非同期 (§116) | ✅ P0修正 |

### Chat GUI

| 優先 | 箇所 | 問題 | 状態 |
|------|------|------|------|
| ~~P1~~ | `send_message()` | raw input trimが先行 (§100) | ✅ UI-5 |
| ~~P1~~ | `last_output_len` (bytes) | 表示がバイト数 (§101) | ✅ UI-5 |
| P2 | Analytics | N turnごと更新で不一致表示 (§102) | 未 |
| ~~P2~~ | New操作 | New Model / New Conversation 意味不明確 (§103) | ✅ §26/§27 |

### 共通 (Architecture)

| 優先 | 内容 | 状態 |
|------|------|------|
| ~~P1~~ | `desktop/` 共通層 (FileKind/FileCommand/DropRouter/fonts) (§78/§82/§95/§122) | ✅ UI-2 |
| ~~P2~~ | route_drop() + fonts::setup_fonts() を両GUIに接続 | ✅ P2修正 |
| ~~P2~~ | Windows Native Menu (§88-94) | ✅ UI-6/7/8 |
| ~~P2~~ | Keyboard shortcuts Ctrl+N/O/S/Shift+S (§92) | ✅ UI-6/7/8 |
| ~~P2~~ | Chat/Trainer の setup_fonts を desktop::fonts::setup_fonts に切り替え | ✅ P2修正 |

---

## ロードマップ

### コアモデル Phases

| Phase | 内容 | 状態 |
|-------|------|------|
| D (P0) | Generation cycle detection, EOS, seed/output分離 | ✅ 完了 |
| B | Representation Lineage (RepresentationStore) | ✅ 完了 |
| C | Experience/Replay 分離 (external_route_evidence) | ✅ 完了 |
| E | Factorization Pressure 修正 (merge_right_reuse) | ✅ 完了 |
| F | TransformKind + conditional merge (§17修正) | ✅ 完了 |
| G | RelationStore canonical化 | 未着手 |
| H | Memory Budget | 未着手 |
| I | Core/Overlay physical split | 未着手 |
| J | Generalization real tests (GEN-01..04) | ✅ §48 |

### Desktop UI Phases (§136)

| Phase | 内容 | 状態 |
|-------|------|------|
| UI-1 | README/CURRENT_STATE/spec現状整理 | ✅ 完了 |
| UI-2 | FileKind / FileDialogSpec / ModelFileService 共通層 | ✅ 完了 |
| UI-3 | D&D共通化 (DropRouter) | ✅ 完了 (drop.rs) |
| UI-4 | Trainer state machine修正 (Save error, fingerprint, Running guard, Resume) | ✅ 完了 |
| UI-5 | Chat GUI修正 (raw input, last_output_chars) | ✅ 完了 |
| UI-6 | Windows Native Menu Spike (muda 0.20 互換確認) | ✅ 完了 |
| UI-7 | Native Menu本実装 (Chat GUI, NativeMenu::build/attach/poll) | ✅ 完了 |
| UI-8 | Trainer Native Menu + File操作統合 | ✅ 完了 |
| UI-9 | README最終更新 + docs/spec更新 | ✅ 完了 |
| §35 | Desktop dialogs SSOT (dialogs.rs) | ✅ 完了 |
| §38 | Native Menu primary File UI (toolbar hidden on Windows) | ✅ 完了 |
| §39 | TrainerMenu + OpenDataset command | ✅ 完了 |
| §41 | Trainer Dirty Save/Discard/Cancel guard | ✅ 完了 |
