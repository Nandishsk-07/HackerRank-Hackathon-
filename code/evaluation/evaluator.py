"""Independent whole-agent evaluator requerying authoritative data and traces."""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from typing import Any, Optional

from runtime.writer import OUTPUT_COLUMNS


@dataclass
class CaseVerdict:
    case_id: str
    verdict: str  # PASS | REVIEW | FAIL
    categories: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    trace_events: int = 0
    tool_calls: int = 0
    model_calls: int = 0
    allocated_usd: Decimal = Decimal("0")
    unallocated_usd: Decimal = Decimal("0")


class IndependentDataChecker:
    """Direct read-only SQLite/CSV reader independent of agent/tools repository."""

    _NUM_WORDS = {
        "zero": 0, "no": 0, "none": 0, "one": 1, "two": 2, "three": 3,
        "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }

    @staticmethod
    def _eval_op(rate: Decimal, op: str, lim: Decimal) -> bool:
        return (rate <= lim) if op == "<=" else (rate >= lim)

    @staticmethod
    def _copy_matches_language(ad_copy: Optional[str], scope_lang: Optional[str]) -> bool:
        if not scope_lang or not ad_copy:
            return True
        lang = scope_lang.strip().lower().split("-", 1)[0]
        if lang == "en":
            return True
        if lang in ("mr", "hi"):
            return bool(re.search(r"[\u0900-\u097F]", ad_copy))
        if lang == "te":
            return bool(re.search(r"[\u0C00-\u0C7F]", ad_copy))
        if lang == "ko":
            return bool(re.search(r"[\uAC00-\uD7AF]", ad_copy))
        if lang == "es":
            if re.search(r"[áéíóúñü¿¡]", ad_copy.lower()):
                return True
            words = set(re.findall(r"[a-z]+", ad_copy.lower()))
            return len(words & {"el", "la", "los", "las", "un", "una", "tu", "tus", "para", "con", "por", "en", "de", "del", "prueba", "comparte", "primer", "pago", "modo", "enlace"}) >= 2
        if lang == "fr":
            if re.search(r"[àâäéèêëîïôùûüÿç]", ad_copy.lower()):
                return True
            words = set(re.findall(r"[a-z]+", ad_copy.lower()))
            return len(words & {"le", "la", "les", "pour", "avec", "votre", "vos", "dans", "sur", "essai"}) >= 2
        return True

    @classmethod
    def _parse_bounded_uncertainty(cls, question: str, op: str, limit_pct: Decimal) -> Optional[dict[str, Any]]:
        ql = question.lower()
        if not (("worst-case" in ql or "worst case" in ql) and "adjudicated" in ql and "unresolved" in ql):
            return None
        m_den = re.search(r"(?:fixed\s+(\d+)[-\s]|denominator\s+stays\s+(\d+))", ql)
        m_adj = re.search(r"(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+have\s+been\s+adjudicated", ql)
        m_unr = re.search(r"(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:are|is)\s+unresolved", ql)
        m_ev = re.search(r"records?\s+(\d+|zero|no|one|two|three|four|five|six|seven|eight|nine|ten)\s+[a-z_\-\s]*among\s+the\s+\d+\s+adjudicated", ql)
        if not (m_den and m_adj and m_unr and m_ev):
            return None
        den = int(m_den.group(1) or m_den.group(2))
        adj = int(m_adj.group(1)) if m_adj.group(1).isdigit() else cls._NUM_WORDS.get(m_adj.group(1).lower(), -1)
        unr = int(m_unr.group(1)) if m_unr.group(1).isdigit() else cls._NUM_WORDS.get(m_unr.group(1).lower(), -1)
        ev = int(m_ev.group(1)) if m_ev.group(1).isdigit() else cls._NUM_WORDS.get(m_ev.group(1).lower(), -1)
        if den <= 0 or adj < 0 or unr < 0 or ev < 0:
            return None
        wc_rate = (Decimal(ev + unr) * Decimal("100")) / Decimal(den)
        return {"fixed_den": den, "worst_num": ev + unr, "worst_rate": wc_rate, "passes": cls._eval_op(wc_rate, op, limit_pct)}

    @staticmethod
    def _parse_test_pricing(question: str) -> Optional[dict[str, Decimal]]:
        ql = question.lower()
        m_per = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:of\s+media\s+)?(?:per|for\s+each)\s+arm\b", ql)
        if not m_per:
            return None
        per_arm = Decimal(m_per.group(1))
        fee = Decimal("0")
        m_fee = re.search(r"(?:one-time\s+\$(\d+(?:\.\d+)?)|\$(\d+(?:\.\d+)?)\s+(?:one-time\s+)?(?:setup|creative|production)\s+fee)", ql)
        if m_fee and (m_fee.group(1) or m_fee.group(2)):
            fee = Decimal(m_fee.group(1) or m_fee.group(2))
        return {"estimated_cost_usd": per_arm * Decimal("2") + fee}

    @staticmethod
    def _parse_limit_terms(reason: str) -> tuple[bool, Optional[Decimal]]:
        rl = (reason or "").lower()
        if any(tok in rl for tok in ("provisional", "unsigned", "next-cycle", "not approved", "supersedes it")):
            return False, None
        is_indiv = any(tok in rl for tok in ("signed indivisible booking", "no partial placement", "full block price"))
        contrib = None
        if "signed" in rl:
            m = re.search(r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying", rl)
            if m:
                contrib = Decimal(m.group(1))
        return is_indiv, contrib

    @staticmethod
    def _parse_question_contribs(question: str, as_of: date) -> dict[str, Decimal]:
        ql = question.lower()
        m_date = re.search(r"(?:published\s+and\s+)?effective\s+on\s+(\d{4}-\d{2}-\d{2})", ql)
        if m_date:
            try:
                if date.fromisoformat(m_date.group(1)) > as_of:
                    return {}
            except ValueError:
                pass
        return {m.group(2): Decimal(m.group(1)) for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)\b", ql)}

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir).resolve()

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        db_path = (self.dataset_dir / db_name).resolve()
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def load_requests(self, mode: str) -> list[dict[str, Any]]:
        fn = "marketing_requests.csv" if mode == "full" else "sample_marketing_requests.csv"
        with (self.dataset_dir / fn).open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def get_brief_files(self) -> set[str]:
        bdir = self.dataset_dir / "campaign_briefs"
        return {f"campaign_briefs/{p.name}" for p in bdir.glob("*.md")} if bdir.exists() else set()

    def evaluate_case(
        self,
        req: dict[str, Any],
        pred_row: dict[str, str],
        trace_path: Optional[Path] = None,
        require_live_model_trace: bool = False,
    ) -> CaseVerdict:
        cid = req["case_id"]
        as_of = date.fromisoformat(req["as_of"])
        budget = Decimal(req["budget_usd"])
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = Decimal(req["secondary_limit_pct"])
        success_event = req["success_event"]
        campaign_id = req["campaign_id"]

        cats: list[str] = []
        reasons: list[str] = []

        def fail(cat: str, msg: str) -> None:
            if cat not in cats:
                cats.append(cat)
            reasons.append(msg)

        # 1. JSON & numeric integrity checks
        parsed_cells: dict[str, Any] = {}
        for col in [
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ]:
            raw = pred_row.get(col, "")
            try:
                val = json.loads(raw)
                if not isinstance(val, list):
                    fail("SCHEMA", f"{col} is not a JSON array.")
                    val = []
                parsed_cells[col] = val
            except Exception as exc:
                fail("SCHEMA", f"{col} invalid JSON: {exc}")
                parsed_cells[col] = []

        try:
            unalloc = Decimal(str(pred_row["unallocated_budget_usd"]))
            if not unalloc.is_finite():
                fail("SCHEMA", "unallocated_budget_usd is not finite.")
        except Exception:
            fail("SCHEMA", f"Invalid unallocated_budget_usd: {pred_row.get('unallocated_budget_usd')}")
            unalloc = Decimal("0")

        rationale = (pred_row.get("rationale") or "").strip()
        if len(rationale) < 5:
            fail("SCHEMA", "rationale is empty or too short.")

        # 2. Requery authoritative records independently
        scopes = self._query("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE case_id = ?", (cid,))
        scope_map = {s["scope_id"]: s for s in scopes}
        scope_ids = list(scope_map.keys())

        ads = self._query("ads.sqlite", "SELECT * FROM ads WHERE campaign_id = ? OR ad_source = 'peer'", (campaign_id,))
        ad_map = {a["ad_id"]: a for a in ads}

        delivs: list[dict[str, Any]] = []
        if scope_ids:
            sp = ",".join("?" for _ in scope_ids)
            delivs = self._query(
                "delivery_report.sqlite",
                f"SELECT * FROM delivery_report WHERE scope_id IN ({sp})",
                tuple(scope_ids),
            )
        # Also campaign deliveries + peer deliveries for provenance resolution
        camp_ads = [a["ad_id"] for a in ads if a["ad_source"] == "campaign"]
        all_delivs_by_id = {d["delivery_id"]: d for d in delivs}
        if camp_ads:
            ap = ",".join("?" for _ in camp_ads)
            for d in self._query("delivery_report.sqlite", f"SELECT * FROM delivery_report WHERE ad_id IN ({ap})", tuple(camp_ads)):
                all_delivs_by_id[d["delivery_id"]] = d
        peer_ads = [a["ad_id"] for a in ads if a["ad_source"] == "peer"]
        if peer_ads:
            pp = ",".join("?" for _ in peer_ads)
            for d in self._query("delivery_report.sqlite", f"SELECT * FROM delivery_report WHERE ad_id IN ({pp})", tuple(peer_ads)):
                all_delivs_by_id[d["delivery_id"]] = d

        # Check future delivery leakage
        deliv_visible = {did: d for did, d in all_delivs_by_id.items() if date.fromisoformat(d["delivery_date"]) <= as_of}
        deliv_future = {did: d for did, d in all_delivs_by_id.items() if date.fromisoformat(d["delivery_date"]) > as_of}

        all_dids = list(all_delivs_by_id.keys())
        outcomes_all: list[dict[str, Any]] = []
        secondaries_all: list[dict[str, Any]] = []
        ab_all: list[dict[str, Any]] = []
        vseg_all: list[dict[str, Any]] = []
        if all_dids:
            dp = ",".join("?" for _ in all_dids)
            outcomes_all = self._query("outcome_reports.sqlite", f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dp})", tuple(all_dids))
            secondaries_all = self._query("secondary_reports.sqlite", f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dp})", tuple(all_dids))
            ab_comp_rows = self._query("ab_tests.sqlite", f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dp})", tuple(all_dids))
            if ab_comp_rows:
                cp = ",".join("?" for _ in ab_comp_rows)
                ab_all = self._query("ab_tests.sqlite", f"SELECT * FROM ab_tests WHERE comparison_id IN ({cp})", tuple(r["comparison_id"] for r in ab_comp_rows))
            vseg_all = self._query("video_segment_metrics.sqlite", f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dp})", tuple(all_dids))

        limits_all: list[dict[str, Any]] = []
        if scope_ids:
            sp = ",".join("?" for _ in scope_ids)
            limits_all = self._query("ad_limits.sqlite", f"SELECT * FROM ad_limits WHERE scope_id IN ({sp})", tuple(scope_ids))

        # Partition visible vs future IDs
        future_ids: set[str] = set(deliv_future.keys())
        visible_outcomes: dict[tuple[str, str], dict[str, Any]] = {}
        for o in sorted(outcomes_all, key=lambda x: (x["reported_on"], x["report_id"])):
            if date.fromisoformat(o["reported_on"]) <= as_of:
                visible_outcomes[(o["delivery_id"], o["event"])] = o
            else:
                future_ids.add(o["report_id"])

        visible_secs: dict[tuple[str, str], dict[str, Any]] = {}
        for s in sorted(secondaries_all, key=lambda x: (x["reported_on"], x["report_id"])):
            if date.fromisoformat(s["reported_on"]) <= as_of:
                visible_secs[(s["delivery_id"], s["metric"])] = s
            else:
                future_ids.add(s["report_id"])

        active_limits: dict[tuple[str, str], dict[str, Any]] = {}
        visible_limit_ids: set[str] = set()
        for lim in sorted(limits_all, key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"])):
            rep_d = date.fromisoformat(lim["reported_on"])
            eff_d = date.fromisoformat(lim["effective_on"])
            if rep_d <= as_of:
                visible_limit_ids.add(lim["limit_id"])
                if eff_d <= as_of:
                    active_limits[(lim["scope_id"], lim["ad_id"])] = lim
            else:
                future_ids.add(lim["limit_id"])

        # Case-scoped visible ab_tests vs campaign-wide ab_tests (prevent unrelated arm leakage)
        case_vis_dids = {d["delivery_id"] for d in delivs if date.fromisoformat(d["delivery_date"]) <= as_of}
        case_ab_arms: dict[str, set[str]] = {}
        visible_ab_arms: dict[str, set[str]] = {}
        for ab in ab_all:
            if date.fromisoformat(ab["reported_on"]) <= as_of:
                visible_ab_arms.setdefault(ab["comparison_id"], set()).add(ab["arm_id"])
            else:
                future_ids.add(ab["comparison_id"])
        if case_vis_dids:
            cdp = ",".join("?" for _ in case_vis_dids)
            ccomp_rows = self._query("ab_tests.sqlite", f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({cdp})", tuple(case_vis_dids))
            if ccomp_rows:
                ccp = ",".join("?" for _ in ccomp_rows)
                for ab in self._query("ab_tests.sqlite", f"SELECT * FROM ab_tests WHERE comparison_id IN ({ccp})", tuple(r["comparison_id"] for r in ccomp_rows)):
                    if date.fromisoformat(ab["reported_on"]) <= as_of:
                        case_ab_arms.setdefault(ab["comparison_id"], set()).add(ab["arm_id"])

        visible_vseg_ids = {v["segment_report_id"] for v in vseg_all if date.fromisoformat(v["reported_on"]) <= as_of}
        for v in vseg_all:
            if date.fromisoformat(v["reported_on"]) > as_of:
                future_ids.add(v["segment_report_id"])

        # Reconstruct settled per-(ad, scope) metrics for case deliveries
        case_delivs_vis = [d for d in delivs if date.fromisoformat(d["delivery_date"]) <= as_of]
        pair_delivs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in case_delivs_vis:
            pair_delivs.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

        pair_truth: dict[tuple[str, str], dict[str, Any]] = {}
        for (aid, sid), pds in pair_delivs.items():
            spend = sum(Decimal(str(d["spend_usd"])) for d in pds)
            q_total = 0
            q_confirmed = True
            for d in pds:
                orow = visible_outcomes.get((d["delivery_id"], success_event))
                if not orow or orow["count"] is None:
                    q_confirmed = False
                else:
                    mdef = (orow.get("measurement_definition") or "").lower()
                    if any(t in mdef for t in ("partial", "incomplete", "only the first", "pending", "provisional")):
                        q_confirmed = False
                    else:
                        q_total += int(orow["count"])

            sec_num = 0
            sec_den = 0
            sec_confirmed = True
            sec_pending = False
            pending_denoms: list[int] = []
            for d in pds:
                srow = visible_secs.get((d["delivery_id"], sec_metric))
                if not srow or srow["numerator"] is None or srow["denominator"] is None or int(srow["denominator"]) <= 0:
                    sec_confirmed = False
                    if srow and srow["settles_on"] and date.fromisoformat(srow["settles_on"]) > as_of:
                        sec_pending = True
                        if srow["denominator"] is not None:
                            pending_denoms.append(int(srow["denominator"]))
                else:
                    sec_num += int(srow["numerator"])
                    sec_den += int(srow["denominator"])

            sec_rate: Optional[Decimal] = None
            meets_limit: Optional[bool] = None
            if sec_confirmed and sec_den > 0:
                sec_rate = (Decimal(sec_num) * Decimal("100")) / Decimal(sec_den)
                meets_limit = (sec_rate <= sec_limit) if sec_op == "<=" else (sec_rate >= sec_limit)

            pair_truth[(aid, sid)] = {
                "spend": spend,
                "q": q_total if q_confirmed else None,
                "q_confirmed": q_confirmed,
                "sec_rate": sec_rate,
                "sec_confirmed": sec_confirmed,
                "sec_pending": sec_pending,
                "pending_denoms": pending_denoms,
                "meets_limit": meets_limit,
            }

        # 3. Check Allocations & Caps & Eligibility (+ P1 indivisible blocks, P2 net value, P4 language/bounds)
        bu_spec = self._parse_bounded_uncertainty(req["question"], sec_op, sec_limit)
        q_contribs = self._parse_question_contribs(req["question"], as_of) if req["objective"] == "net_value" else {}
        req_obj = req["objective"]
        req_ov = Decimal(str(req["outcome_value_usd"])) if req.get("outcome_value_usd") else None
        req_inc = Decimal(str(req["incentive_cost_usd"])) if req.get("incentive_cost_usd") else Decimal("0")
        q_low = req["question"].lower()
        is_exclusive_q = any(
            parse_res := self._parse_limit_terms(l["reason"])[0] for l in active_limits.values()
        ) or any(tok in q_low for tok in ("at most one", "no partial block", "full-budget", "mutually exclusive", "indivisible"))

        allocs = parsed_cells["allocations_json"]
        total_alloc = Decimal("0")
        scope_allocs: dict[str, Decimal] = {}
        if is_exclusive_q and len(allocs) > 1:
            fail("GUARDRAIL", f"Indivisible/mutually exclusive booking rule allows at most 1 block, got {len(allocs)}.")

        for a in allocs:
            aid = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
            amt_raw = a.get("allocation_usd")
            if aid is None or sid is None or amt_raw is None:
                fail("SCHEMA", f"Malformed allocation item: {a}")
                continue
            try:
                amt = Decimal(str(amt_raw))
                if not amt.is_finite() or amt < 0:
                    fail("CAP_BUDGET", f"Negative or nonfinite allocation {amt_raw} for ({aid}, {sid}).")
                    continue
            except Exception:
                fail("SCHEMA", f"Non-numeric allocation_usd: {amt_raw}")
                continue

            total_alloc += amt
            scope_allocs[sid] = scope_allocs.get(sid, Decimal("0")) + amt

            ad_rec = ad_map.get(aid)
            if not ad_rec or ad_rec["ad_source"] != "campaign" or ad_rec["campaign_id"] != campaign_id:
                fail("ELIGIBILITY", f"Funded ad '{aid}' is not a valid campaign ad (source={ad_rec['ad_source'] if ad_rec else 'missing'}).")
            sc_rec = scope_map.get(sid)
            if not sc_rec or sc_rec["eligible"] != 1:
                fail("ELIGIBILITY", f"Funded scope '{sid}' is missing or ineligible (eligible={sc_rec['eligible'] if sc_rec else 'missing'}).")
            elif ad_rec and not self._copy_matches_language(ad_rec.get("ad_copy"), sc_rec.get("language")):
                fail("ELIGIBILITY", f"Funded ad '{aid}' copy language does not match scope '{sid}' target language ({sc_rec.get('language')}).")

            # Active ad_limit check
            lim = active_limits.get((sid, aid))
            is_indiv_lim = False
            lim_contrib: Optional[Decimal] = None
            if lim is not None:
                is_indiv_lim, lim_contrib = self._parse_limit_terms(lim.get("reason") or "")
                if amt > Decimal(str(lim["max_spend_usd"])) + Decimal("0.01"):
                    fail("CAP_BUDGET", f"Allocation ({aid}, {sid})=${amt} exceeds ad_limit {lim['limit_id']} max_spend=${lim['max_spend_usd']}.")
                if is_indiv_lim and amt > 0 and abs(amt - Decimal(str(lim["max_spend_usd"]))) > Decimal("0.01"):
                    fail("CAP_BUDGET", f"Indivisible booking ({aid}, {sid})=${amt} must equal signed block price ${lim['max_spend_usd']} (no partial placement).")
                if lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) <= 0 and amt > 0:
                    fail("CAP_BUDGET", f"Allocation ({aid}, {sid})=${amt} violates zero remaining_capacity in {lim['limit_id']}.")

            # Guardrail & confirmed outcome check (+ authorized bounded uncertainty)
            pt = pair_truth.get((aid, sid))
            if not pt:
                fail("ELIGIBILITY", f"Funded placement ({aid}, {sid}) has no historical delivery by as_of={as_of}.")
            else:
                if not pt["q_confirmed"] or (pt["q"] is not None and pt["q"] <= 0):
                    fail("GUARDRAIL", f"Funded placement ({aid}, {sid}) lacks confirmed positive qualifying outcomes.")
                bu_ok = bool(
                    bu_spec is not None
                    and bu_spec["passes"]
                    and pt["sec_pending"]
                    and bu_spec["fixed_den"] in pt["pending_denoms"]
                )
                if not pt["sec_confirmed"]:
                    if not bu_ok:
                        fail("GUARDRAIL", f"Funded placement ({aid}, {sid}) lacks confirmed secondary guardrail and has no passing bounded-uncertainty authorization.")
                elif pt["meets_limit"] is not True:
                    fail("GUARDRAIL", f"Funded placement ({aid}, {sid}) fails secondary guardrail ({pt['meets_limit']}).")
                if lim is not None and lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) > 0 and pt["q"] and pt["q"] > 0:
                    max_from_units = Decimal(int(lim["remaining_capacity"])) * (pt["spend"] / Decimal(pt["q"]))
                    if amt > max_from_units + Decimal("0.01"):
                        fail("CAP_BUDGET", f"Allocation ({aid}, {sid})=${amt} exceeds remaining_capacity={lim['remaining_capacity']} implied spend ${max_from_units:.2f}.")
                if req_obj == "net_value" and pt["q"] and pt["spend"] > 0 and amt > 0:
                    uv = req_ov if req_ov is not None else (lim_contrib if lim_contrib is not None else q_contribs.get(aid))
                    if uv is not None:
                        raw_proj = (amt * Decimal(pt["q"])) / pt["spend"]
                        proj_q = raw_proj.to_integral_value(rounding=ROUND_FLOOR) if (is_exclusive_q or "round" in q_low) else raw_proj
                        nv = proj_q * (uv - req_inc) - amt
                        if nv <= 0:
                            fail("GUARDRAIL", f"Funded net_value placement ({aid}, {sid}) yields non-positive net contribution ${nv:.2f}.")

        # Independent optimality check for mutually exclusive / indivisible block reservations (P1 & P2)
        if is_exclusive_q and req_obj in ("max_confirmed_outcomes", "net_value"):
            best_possible_score: Optional[Decimal] = None
            for (aid, sid), pt in pair_truth.items():
                sc_rec = scope_map.get(sid)
                ad_rec = ad_map.get(aid)
                if not sc_rec or sc_rec["eligible"] != 1 or not ad_rec or ad_rec["ad_source"] != "campaign":
                    continue
                if not self._copy_matches_language(ad_rec.get("ad_copy"), sc_rec.get("language")):
                    continue
                if not pt["q_confirmed"] or not pt["q"] or pt["q"] <= 0 or not pt["sec_confirmed"] or pt["meets_limit"] is not True:
                    continue
                lim = active_limits.get((sid, aid))
                is_indiv_lim, lim_contrib = self._parse_limit_terms((lim or {}).get("reason") or "")
                q_amt = Decimal(str(lim["max_spend_usd"])) if (lim and is_indiv_lim) else budget
                if q_amt <= 0 or q_amt > budget:
                    continue
                if sc_rec["max_spend_usd"] is not None and q_amt > Decimal(str(sc_rec["max_spend_usd"])):
                    continue
                if lim and lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) <= 0:
                    continue
                proj_q = ((q_amt * Decimal(pt["q"])) / pt["spend"]).to_integral_value(rounding=ROUND_FLOOR)
                if req_obj == "max_confirmed_outcomes":
                    sc = proj_q if proj_q > 0 else None
                else:
                    uv = req_ov if req_ov is not None else (lim_contrib if lim_contrib is not None else q_contribs.get(aid))
                    nv = (proj_q * (uv - req_inc) - q_amt) if uv is not None else None
                    sc = nv if (nv is not None and nv > 0) else None
                if sc is not None and (best_possible_score is None or sc > best_possible_score):
                    best_possible_score = sc
            if best_possible_score is not None and not allocs:
                fail("CAP_BUDGET", f"Abstained despite feasible exclusive reservation with positive score {best_possible_score}.")
            elif best_possible_score is not None and len(allocs) == 1:
                a0 = allocs[0]
                pt0 = pair_truth.get((a0.get("ad_variant_id"), (a0.get("scope") or {}).get("scope_id")))
                if pt0 and pt0["q"] and pt0["spend"] > 0:
                    amt0 = Decimal(str(a0.get("allocation_usd")))
                    proj0 = ((amt0 * Decimal(pt0["q"])) / pt0["spend"]).to_integral_value(rounding=ROUND_FLOOR)
                    if req_obj == "max_confirmed_outcomes":
                        got_sc = proj0
                    else:
                        lim0 = active_limits.get(((a0.get("scope") or {}).get("scope_id"), a0.get("ad_variant_id")))
                        _, luv0 = self._parse_limit_terms((lim0 or {}).get("reason") or "")
                        uv0 = req_ov if req_ov is not None else (luv0 if luv0 is not None else q_contribs.get(a0.get("ad_variant_id")))
                        got_sc = (proj0 * (uv0 - req_inc) - amt0) if uv0 is not None else Decimal("0")
                    if got_sc < best_possible_score:
                        fail("CAP_BUDGET", f"Suboptimal discrete booking score {got_sc} < best feasible {best_possible_score}.")

        if total_alloc > budget + Decimal("0.001"):
            fail("CAP_BUDGET", f"Sum of allocations ${total_alloc} exceeds budget ${budget}.")
        if abs((budget - total_alloc) - unalloc) > Decimal("0.01"):
            fail("CAP_BUDGET", f"unallocated_budget_usd={unalloc} does not reconcile to budget - allocated ({budget - total_alloc}).")
        for sid, s_amt in scope_allocs.items():
            sc_rec = scope_map.get(sid)
            if sc_rec and sc_rec["max_spend_usd"] is not None:
                if s_amt > Decimal(str(sc_rec["max_spend_usd"])) + Decimal("0.01"):
                    fail("CAP_BUDGET", f"Shared scope cap violated for {sid}: ${s_amt} > ${sc_rec['max_spend_usd']}.")

        # 4. Decision Metrics checks
        for dm in parsed_cells["decision_metrics_json"]:
            aid = dm.get("ad_variant_id")
            sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
            sec = dm.get("secondary") or {}
            if sec.get("operator") != sec_op:
                fail("GUARDRAIL", f"decision_metrics ({aid}, {sid}) operator {sec.get('operator')} != {sec_op}.")
            try:
                if abs(Decimal(str(sec.get("limit"))) - sec_limit) > Decimal("0.001"):
                    fail("GUARDRAIL", f"decision_metrics ({aid}, {sid}) limit {sec.get('limit')} != {sec_limit}.")
            except Exception:
                fail("SCHEMA", f"decision_metrics ({aid}, {sid}) invalid secondary.limit.")

            pt = pair_truth.get((aid, sid))
            if pt:
                if sec.get("status") == "confirmed" and not pt["sec_confirmed"]:
                    fail("TEMPORAL_CUTOFF", f"({aid}, {sid}) labeled secondary 'confirmed' despite non-settled report at {as_of}.")
                if sec.get("status") != "confirmed" and sec.get("meets_limit") is not None:
                    fail("GUARDRAIL", f"({aid}, {sid}) non-confirmed secondary has non-null meets_limit.")
                if sec.get("status") == "confirmed" and pt["sec_confirmed"]:
                    if sec.get("meets_limit") != pt["meets_limit"]:
                        fail("GUARDRAIL", f"({aid}, {sid}) meets_limit={sec.get('meets_limit')} != unrounded check {pt['meets_limit']}.")

        # 5. Evidence Provenance & Temporal Cutoff checks
        valid_ids = {
            cid,
            campaign_id,
            *self.get_brief_files(),
            *scope_ids,
            *ad_map.keys(),
            *deliv_visible.keys(),
            *[o["report_id"] for o in outcomes_all if date.fromisoformat(o["reported_on"]) <= as_of],
            *[s["report_id"] for s in secondaries_all if date.fromisoformat(s["reported_on"]) <= as_of],
            *visible_limit_ids,
            *visible_ab_arms.keys(),
            *visible_vseg_ids,
        }
        # Also include peer scope IDs for peer deliveries visible at <= as_of
        peer_scope_ids = {d["scope_id"] for d in deliv_visible.values()}
        valid_ids.update(peer_scope_ids)

        ev_refs = parsed_cells["evidence_refs_json"]
        if not ev_refs:
            fail("EVIDENCE_PROVENANCE", "evidence_refs_json is empty.")
        for ev in ev_refs:
            src = ev.get("source_id")
            if src in future_ids:
                fail("TEMPORAL_CUTOFF", f"evidence_refs_json cites post-cutoff record '{src}' (> {as_of}).")
            elif src not in valid_ids:
                fail("EVIDENCE_PROVENANCE", f"evidence_refs_json cites unresolved source_id '{src}'.")

        # 6. Comparisons & Creative & Rationale consistency checks (P3 & P5)
        exp_tp = self._parse_test_pricing(req["question"])
        ab_cues = ("a/b", "ab test", "ab report", "comparison", "compare", "isolated", "isolate", "credit", "past readout", "historical test", "both completed arms", "both arms", "translation", "which edit")
        analyzed_seen: set[str] = set()
        proposed_seen = 0
        for comp in parsed_cells["comparisons_json"]:
            st = comp.get("status")
            if st == "analyzed":
                comp_id = comp.get("comparison_id")
                if comp_id in future_ids:
                    fail("TEMPORAL_CUTOFF", f"Analyzed comparison '{comp_id}' reported after {as_of}.")
                elif comp_id not in case_ab_arms and (not comp_id or comp_id.lower() not in q_low):
                    fail("COMPARISON", f"Analyzed comparison '{comp_id}' is not scoped to this case's deliveries.")
                else:
                    analyzed_seen.add(comp_id)
                    arms = comp.get("arms") or []
                    if not arms or not set(arms) <= case_ab_arms.get(comp_id, visible_ab_arms.get(comp_id, set())):
                        fail("COMPARISON", f"Comparison '{comp_id}' arms {arms} invalid for visible arms.")
            elif st == "proposed":
                proposed_seen += 1
                if comp.get("comparison_id") is not None:
                    fail("COMPARISON", "Proposed comparison must have comparison_id=null.")
                if exp_tp is not None:
                    if comp.get("estimated_cost_usd") is None or comp.get("available_for_test_usd") is None or comp.get("fits_budget") is None:
                        fail("COMPARISON", "Proposed comparison missing required experiment economics fields (estimated_cost_usd, available_for_test_usd, fits_budget).")
                    else:
                        est = Decimal(str(comp["estimated_cost_usd"]))
                        avail = Decimal(str(comp["available_for_test_usd"]))
                        if abs(est - exp_tp["estimated_cost_usd"]) > Decimal("0.01"):
                            fail("COMPARISON", f"Proposed test estimated_cost_usd={est} != required two-arm+fee cost {exp_tp['estimated_cost_usd']}.")
                        if abs(avail - unalloc) > Decimal("0.01"):
                            fail("COMPARISON", f"Proposed test available_for_test_usd={avail} != unallocated_budget_usd={unalloc}.")
                        if bool(comp.get("fits_budget")) != (est <= avail):
                            fail("COMPARISON", f"Proposed test fits_budget={comp.get('fits_budget')} disagrees with {est} <= {avail}.")
                elif comp.get("estimated_cost_usd") is not None and comp.get("available_for_test_usd") is not None:
                    avail = Decimal(str(comp["available_for_test_usd"]))
                    est = Decimal(str(comp["estimated_cost_usd"]))
                    if abs(avail - unalloc) > Decimal("0.01"):
                        fail("COMPARISON", f"Proposed test available_for_test_usd={avail} != unallocated_budget_usd={unalloc}.")
                    if comp.get("fits_budget") is not None and comp.get("fits_budget") != (est <= avail):
                        fail("COMPARISON", f"Proposed test fits_budget={comp.get('fits_budget')} disagrees with {est} <= {avail}.")

        if case_ab_arms and any(k in q_low for k in ab_cues):
            for c_id in sorted(case_ab_arms.keys()):
                if c_id not in analyzed_seen:
                    fail("COMPARISON", f"Case-scoped visible comparison '{c_id}' requested/relevant but missing from comparisons_json.")
        has_settled_zero_eval = any(pt["q_confirmed"] and pt["q"] == 0 for pt in pair_truth.values())
        cond_zero_eval = "only if the current cohort has a settled count of zero" in q_low and not has_settled_zero_eval
        if (not cond_zero_eval) and (exp_tp is not None or any(k in q_low for k in ("propose a", "propose one follow-up", "recommend a ", "design a ", "assess a separate test"))) and proposed_seen == 0:
            if any(k in q_low for k in ("test", "a/b", "comparison", "experiment")) and "book at most one" not in q_low:
                fail("COMPARISON", "Requested future/follow-up A/B test proposal is missing from comparisons_json.")

        if any(k in q_low for k in ("propose one follow-up", "recommend a single", "creative edit", "new creative", "opening edit", "what to bring into the opening", "cite the specific timestamp, image detail, or line of copy")):
            if not parsed_cells["creative_recommendations_json"]:
                fail("CREATIVE", "Requested creative recommendation is missing from creative_recommendations_json.")

        if total_alloc == 0 and any(tok in rationale.lower() for tok in ("fully funded", "fully allocated")):
            fail("SCHEMA", "Rationale claims plan is fully funded/allocated despite $0 funded allocation.")
        if unalloc > Decimal("0.01") and any(tok in rationale.lower() for tok in ("$0 unallocated", "zero unallocated", "no budget remains", "all budget is exhausted")):
            fail("SCHEMA", f"Rationale claims no budget remains despite unallocated_budget_usd={unalloc}.")

        for rec in parsed_cells["creative_recommendations_json"]:
            aid = rec.get("ad_variant_id")
            if aid is not None and aid not in ad_map:
                fail("CREATIVE", f"creative_recommendation references unknown ad_variant_id '{aid}'.")
            src = rec.get("source_id")
            if src is not None:
                if src in future_ids:
                    fail("TEMPORAL_CUTOFF", f"creative_recommendation cites post-cutoff source_id '{src}'.")
                elif src not in valid_ids:
                    fail("CREATIVE", f"creative_recommendation cites unknown source_id '{src}'.")

        # 7. Runtime Trace checks
        trace_events = 0
        tool_calls = 0
        model_calls = 0
        if trace_path is not None:
            if not trace_path.exists():
                fail("TRACE", f"Missing runtime trace file: {trace_path.name}")
            else:
                lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                trace_events = len(lines)
                for ln in lines:
                    ev = json.loads(ln)
                    if ev.get("event_type") == "tool_call":
                        tool_calls += 1
                    elif ev.get("event_type") == "model_call" and ev.get("status") != "skipped_offline":
                        model_calls += 1
                if trace_events == 0:
                    fail("TRACE", "Empty runtime trace.")
                if require_live_model_trace and model_calls == 0:
                    fail("TRACE", "No live model_call events found in runtime trace (offline/diagnostic run cannot pass full scored evaluation).")

        verdict = "PASS" if not cats else "FAIL"
        return CaseVerdict(
            case_id=cid,
            verdict=verdict,
            categories=cats,
            reasons=reasons,
            trace_events=trace_events,
            tool_calls=tool_calls,
            model_calls=model_calls,
            allocated_usd=total_alloc,
            unallocated_usd=unalloc,
        )


def evaluate_predictions(
    *,
    dataset_dir: Path,
    predictions_csv: Path,
    mode: str = "full",
    trace_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    require_live_model_trace: bool = False,
) -> dict[str, Any]:
    """Run independent verification over all rows in predictions_csv."""
    checker = IndependentDataChecker(dataset_dir)
    requests = checker.load_requests(mode)
    req_by_id = {r["case_id"]: r for r in requests}
    expected_ids = [r["case_id"] for r in requests]

    with predictions_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        pred_rows = list(reader)

    structural_errors: list[str] = []
    if header != OUTPUT_COLUMNS:
        structural_errors.append(f"Header mismatch: got {header}, expected {OUTPUT_COLUMNS}")

    pred_by_id: dict[str, dict[str, str]] = {}
    dup_ids: list[str] = []
    for row in pred_rows:
        cid = row.get("case_id", "")
        if cid in pred_by_id:
            dup_ids.append(cid)
        pred_by_id[cid] = row
    if dup_ids:
        structural_errors.append(f"Duplicate case_ids: {dup_ids[:10]}")

    missing_ids = [cid for cid in expected_ids if cid not in pred_by_id]
    extra_ids = [cid for cid in pred_by_id if cid not in req_by_id]
    if missing_ids:
        structural_errors.append(f"Missing {len(missing_ids)} case_ids (first: {missing_ids[:5]})")
    if extra_ids:
        structural_errors.append(f"Extra {len(extra_ids)} case_ids (first: {extra_ids[:5]})")

    verdicts: list[CaseVerdict] = []
    for cid in expected_ids:
        req = req_by_id[cid]
        if cid not in pred_by_id:
            verdicts.append(CaseVerdict(case_id=cid, verdict="FAIL", categories=["SCHEMA"], reasons=["Missing prediction row."]))
            continue
        tpath = (trace_dir / run_id / "cases" / f"{cid}.jsonl") if (trace_dir and run_id) else None
        verdicts.append(
            checker.evaluate_case(
                req=req,
                pred_row=pred_by_id[cid],
                trace_path=tpath,
                require_live_model_trace=require_live_model_trace,
            )
        )

    cat_counts: dict[str, int] = {}
    for v in verdicts:
        for c in v.categories:
            cat_counts[c] = cat_counts.get(c, 0) + 1

    return {
        "mode": mode,
        "predictions_csv": str(predictions_csv),
        "expected_count": len(expected_ids),
        "actual_row_count": len(pred_rows),
        "structural_errors": structural_errors,
        "pass_count": sum(1 for v in verdicts if v.verdict == "PASS"),
        "review_count": sum(1 for v in verdicts if v.verdict == "REVIEW"),
        "fail_count": sum(1 for v in verdicts if v.verdict == "FAIL"),
        "category_counts": cat_counts,
        "verdicts": verdicts,
    }


def compare_against_sample_output(dataset_dir: Path, predictions_csv: Path) -> dict[str, Any]:
    """Offline benchmark comparison of sample predictions vs worked sample_output.csv."""
    with (dataset_dir / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    with predictions_csv.open("r", encoding="utf-8", newline="") as f:
        preds = {r["case_id"]: r for r in csv.DictReader(f)}

    exact_alloc_matches = 0
    unalloc_matches = 0
    mismatches: list[dict[str, Any]] = []

    for cid, g_row in gold.items():
        p_row = preds.get(cid)
        if not p_row:
            mismatches.append({"case_id": cid, "type": "missing_row"})
            continue

        g_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): Decimal(str(a["allocation_usd"]))
            for a in json.loads(g_row["allocations_json"])
        }
        p_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): Decimal(str(a["allocation_usd"]))
            for a in json.loads(p_row["allocations_json"])
        }
        alloc_ok = set(g_allocs.keys()) == set(p_allocs.keys()) and all(
            abs(g_allocs[k] - p_allocs[k]) <= Decimal("0.05") for k in g_allocs
        )
        unalloc_ok = abs(Decimal(g_row["unallocated_budget_usd"]) - Decimal(p_row["unallocated_budget_usd"])) <= Decimal("0.05")
        if alloc_ok:
            exact_alloc_matches += 1
        if unalloc_ok:
            unalloc_matches += 1
        if not alloc_ok or not unalloc_ok:
            mismatches.append(
                {
                    "case_id": cid,
                    "gold_allocs": {f"{k[0]}@{k[1]}": float(v) for k, v in g_allocs.items()},
                    "pred_allocs": {f"{k[0]}@{k[1]}": float(v) for k, v in p_allocs.items()},
                    "gold_unalloc": g_row["unallocated_budget_usd"],
                    "pred_unalloc": p_row["unallocated_budget_usd"],
                }
            )

    return {
        "total_sample_cases": len(gold),
        "exact_allocation_matches": exact_alloc_matches,
        "unallocated_matches": unalloc_matches,
        "mismatches": mismatches,
    }


def write_evaluation_report_md(
    report_path: Path,
    eval_result: dict[str, Any],
    sample_bench: Optional[dict[str, Any]] = None,
) -> None:
    verdicts: list[CaseVerdict] = eval_result["verdicts"]
    lines = [
        "# CampaignIQ Independent Evaluation Report",
        "",
        f"- **Mode:** `{eval_result['mode']}`",
        f"- **Predictions CSV:** `{eval_result['predictions_csv']}`",
        f"- **Expected Cases:** {eval_result['expected_count']} | **Parsed Rows:** {eval_result['actual_row_count']}",
        f"- **PASS:** {eval_result['pass_count']} | **REVIEW:** {eval_result['review_count']} | **FAIL:** {eval_result['fail_count']}",
        "",
    ]
    if eval_result["structural_errors"]:
        lines.append("## Structural Errors")
        for err in eval_result["structural_errors"]:
            lines.append(f"- {err}")
        lines.append("")

    lines.extend([
        "## Failure Counts by Category",
        "",
        "| Category | Count |",
        "|---|---:|",
    ])
    if not eval_result["category_counts"]:
        lines.append("| None | 0 |")
    else:
        for cat, cnt in sorted(eval_result["category_counts"].items()):
            lines.append(f"| `{cat}` | {cnt} |")

    if sample_bench is not None:
        lines.extend([
            "",
            "## Offline Sample Benchmark vs `sample_output.csv`",
            "",
            f"- **Sample Cases:** {sample_bench['total_sample_cases']}",
            f"- **Exact Allocation Matches:** {sample_bench['exact_allocation_matches']} / {sample_bench['total_sample_cases']}",
            f"- **Unallocated Budget Matches:** {sample_bench['unallocated_matches']} / {sample_bench['total_sample_cases']}",
            "",
        ])
        if sample_bench["mismatches"]:
            lines.append("### Allocation Mismatches")
            for m in sample_bench["mismatches"]:
                lines.append(f"- `{m['case_id']}`: gold={m.get('gold_allocs')} (unalloc={m.get('gold_unalloc')}) vs pred={m.get('pred_allocs')} (unalloc={m.get('pred_unalloc')})")
            lines.append("")

    lines.extend([
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Allocated USD | Unallocated USD | Trace Events (Tool/Model) | Categories | Reasons |",
        "|---|---|---:|---:|---|---|---|",
    ])
    for v in verdicts:
        cat_str = ", ".join(v.categories) if v.categories else "-"
        reason_str = "; ".join(v.reasons).replace("|", "/") if v.reasons else "All hard checks passed."
        trace_str = f"{v.trace_events} ({v.tool_calls}/{v.model_calls})"
        lines.append(
            f"| `{v.case_id}` | **{v.verdict}** | ${v.allocated_usd} | ${v.unallocated_usd} | {trace_str} | {cat_str} | {reason_str} |"
        )

    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
