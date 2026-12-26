#!/usr/bin/env python3
"""Build one batchUpdate payload for the step-1 Doc from the live document JSON.

usage: python3 doc_stage.py stage2|stage3|stage4|stage5
reads  /tmp/doc.json  (tools google-docs get output, copied into this box)
       /downloads/hybrid_v2/v3_doc/tables.json
writes /downloads/hybrid_v2/v3_doc/batch.json
"""
import json, sys

TABLES = json.load(open("/downloads/hybrid_v2/v3_doc/tables.json"))
DOC = json.load(open("/tmp/doc.json"))["document"]
BODY = DOC["tabs"][0]["documentTab"]["body"]["content"]
OUT = "/downloads/hybrid_v2/v3_doc/batch.json"


def paragraphs():
    out = []
    for el in BODY:
        if "paragraph" in el:
            t = "".join(r.get("textRun", {}).get("content", "")
                        for r in el["paragraph"].get("elements", []))
            out.append((el["startIndex"], el["endIndex"], t))
    return out


def tables_in_doc():
    out = []
    for el in BODY:
        if "table" in el:
            rows = []
            for row in el["table"]["tableRows"]:
                rows.append([c["content"][0]["startIndex"] for c in row["tableCells"]])
            out.append({"start": el["startIndex"], "end": el["endIndex"], "cells": rows})
    return out


stage = sys.argv[1]
keys = list(TABLES.keys())

if stage == "stage2":
    ph = [(s, e, t.strip()) for s, e, t in paragraphs() if t.strip() in TABLES]
    print("placeholders:", len(ph), "tables:", len(keys))
    assert [t for _, _, t in ph] == keys, f"order mismatch: {[t for _,_,t in ph]}"
    reqs = [{"insertTable": {"location": {"index": s},
                             "rows": len(TABLES[k]), "columns": len(TABLES[k][0])}}
            for (s, e, k) in reversed(ph)]
    json.dump({"requests": reqs}, open(OUT, "w"))
    print("stage2: insertTable requests", len(reqs))

elif stage == "stage3":
    ph = [(s, e, t.strip()) for s, e, t in paragraphs() if t.strip() in TABLES]
    print("placeholders left:", len(ph))
    reqs = [{"deleteContentRange": {"range": {"startIndex": s, "endIndex": e}}}
            for s, e, t in sorted(ph, reverse=True)]
    json.dump({"requests": reqs}, open(OUT, "w"))
    print("stage3: delete requests", len(reqs))

elif stage == "stage4":
    tabs = tables_in_doc()
    print("tables in doc:", len(tabs))
    assert len(tabs) == len(keys), "table count mismatch"
    reqs = []
    for key, tb in zip(keys, tabs):
        rows = TABLES[key]
        assert len(tb["cells"]) == len(rows), f"{key}: rows {len(tb['cells'])} vs {len(rows)}"
        for cells, vals in zip(tb["cells"], rows):
            assert len(cells) == len(vals), f"{key}: cols"
            for idx, val in zip(cells, vals):
                reqs.append((idx, {"insertText": {"location": {"index": idx},
                                                  "text": str(val)}}))
    reqs.sort(key=lambda x: -x[0])
    json.dump({"requests": [r for _, r in reqs]}, open(OUT, "w"))
    print("stage4: cell insertText requests", len(reqs))

elif stage == "stage5":
    tabs = tables_in_doc()
    assert len(tabs) == len(keys), "table count mismatch"
    reqs = []
    for key, tb in zip(keys, tabs):
        ncols = len(TABLES[key][0])
        prof = {4: [212, 85, 85, 86], 5: [150, 80, 76, 81, 81]}.get(ncols, [468 // ncols] * ncols)
        for ci, w in enumerate(prof):
            reqs.append({"updateTableColumnProperties": {
                "tableStartLocation": {"index": tb["start"]},
                "columnIndices": [ci],
                "tableColumnProperties": {"widthType": "FIXED_WIDTH",
                                          "width": {"magnitude": w, "unit": "PT"}},
                "fields": "widthType,width"}})
    for el in BODY:
        if "table" not in el:
            continue
        for c in el["table"]["tableRows"][0]["tableCells"]:
            for p in c["content"]:
                if "paragraph" not in p:
                    continue
                t = "".join(r.get("textRun", {}).get("content", "")
                            for r in p["paragraph"].get("elements", []))
                if t.strip():
                    reqs.append({"updateTextStyle": {
                        "range": {"startIndex": p["startIndex"],
                                  "endIndex": p["startIndex"] + len(t.rstrip("\n"))},
                        "textStyle": {"bold": True}, "fields": "bold"}})
    json.dump({"requests": reqs}, open(OUT, "w"))
    print("stage5: requests", len(reqs))
else:
    raise SystemExit("unknown stage")
