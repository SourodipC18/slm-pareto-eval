"""Phase 4: SQL CFG/GBNF and JSON-Schema constrained decoding definitions."""

from __future__ import annotations

import json
from typing import Any

from verifier.models import JsonTaskSpec, SqlTaskSpec

# Read-only SQLite SELECT grammar in GBNF (llama.cpp / xgrammar CFG compatible).
SQL_SELECT_GBNF = r"""
root        ::= ws? with-clause? select-stmt ";"? ws?
with-clause ::= "WITH" ws cte-def ("," ws cte-def)* ws
cte-def     ::= ident ws "AS" ws "(" ws? select-stmt ws? ")"
select-stmt ::= "SELECT" ws distinct? select-list ws "FROM" ws table-ref join-clause* where-clause? group-clause? having-clause? order-clause? limit-clause?
distinct    ::= "DISTINCT" ws
select-list ::= expr-alias ("," ws? expr-alias)*
expr-alias  ::= expr (ws "AS" ws ident)?
table-ref   ::= ident (ws ident)?
join-clause ::= ws ("INNER" ws | "LEFT" ws)? "JOIN" ws table-ref ws "ON" ws condition
where-clause  ::= ws "WHERE" ws condition
group-clause  ::= ws "GROUP BY" ws expr ("," ws? expr)*
having-clause ::= ws "HAVING" ws condition
order-clause  ::= ws "ORDER BY" ws expr (ws ("ASC" | "DESC"))? ("," ws? expr (ws ("ASC" | "DESC"))?)*
limit-clause  ::= ws "LIMIT" ws number
condition   ::= expr ws? comp-op ws? expr (ws ("AND" | "OR") ws condition)*
comp-op     ::= "=" | "!=" | "<" | "<=" | ">" | ">=" | "IN" | "IS"
expr        ::= agg-call | func-call | col-ref | string-lit | number | "(" ws? expr ws? arith-op ws? expr ws? ")"
arith-op    ::= "+" | "-" | "*" | "/"
agg-call    ::= ("COUNT" | "SUM" | "AVG" | "MIN" | "MAX") "(" ws? ("*" | distinct? expr) ws? ")"
func-call   ::= ("ROUND" | "COALESCE" | "LOWER" | "UPPER") "(" ws? expr ("," ws? expr)* ws? ")"
col-ref     ::= (ident ".")? ident
ident       ::= [a-zA-Z_][a-zA-Z0-9_]*
number      ::= "-"? [0-9]+ ("." [0-9]+)?
string-lit  ::= "'" [^']* "'"
ws          ::= [ \t\r\n]+
""".strip()


def build_decoding_constraint(
    task: SqlTaskSpec | JsonTaskSpec,
    decoding_mode: str,
) -> dict[str, Any]:
    """Return engine-ready decoding constraints for vLLM (xgrammar/outlines) or llama.cpp."""
    if decoding_mode == "unconstrained":
        return {"mode": "unconstrained", "extra_body": {}}

    if isinstance(task, JsonTaskSpec):
        return {
            "mode": "fsm_grammar",
            "backend": "xgrammar_json_schema",
            "extra_body": {
                "guided_json": task.json_schema,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": task.schema_id,
                        "strict": True,
                        "schema": task.json_schema,
                    },
                },
            },
        }

    return {
        "mode": "fsm_grammar",
        "backend": "xgrammar_cfg_gbnf",
        "extra_body": {
            "guided_grammar": SQL_SELECT_GBNF,
            "grammar": SQL_SELECT_GBNF,
        },
        "schema_json_summary": json.dumps({"schema_id": task.schema_id}),
    }
