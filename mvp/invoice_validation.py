"""Нормализация числовых полей и проверка арифметики инвойса."""

from decimal import Decimal, InvalidOperation


ITEM_NUMBERS = ("item_number", "item_quantity", "item_unit_price", "item_line_amount")
TOTAL_NUMBERS = (
    "total_quantity", "total_goods_value", "invoice_total", "freight_amount",
    "discount_amount", "tax_amount", "item_boxes_count_total",
)
CHECKS = {
    "item_line_amount": "line_amounts_match_unit_prices",
    "total_quantity": "quantity_sum_matches_total",
    "total_goods_value": "line_amount_sum_matches_total_goods_value",
}


def _number(field):
    if not isinstance(field, dict):
        return None
    value = field.get("value")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    text = "".join(str(value).split())
    if "," in text and "." in text:
        thousands = "." if text.rfind(",") > text.rfind(".") else ","
        text = text.replace(thousands, "")
    if text.count(",") == 1:
        text = text.replace(",", ".")
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    field["value"] = _json_number(number)
    return number


def _json_number(number):
    return int(number) if number == number.to_integral_value() else float(number)


def _unit(field):
    value = field.get("unit") if isinstance(field, dict) else None
    return value.strip().casefold() if isinstance(value, str) and value.strip() else None


def validate_invoice(result):
    """Сравнение использует напечатанные значения из ответа и не меняет raw_text."""
    documents = result.get("documents")
    if not isinstance(documents, list) or len(documents) != 1 or not isinstance(documents[0], dict):
        raise ValueError("Ответ для инвойса должен содержать один документ")
    document = documents[0]
    document["document_type"] = "commercial_invoice"
    items = document.get("items", [])
    totals = document.get("totals", {})
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items) or not isinstance(totals, dict):
        raise ValueError("Ответ для инвойса содержит некорректные товары или итоги")

    totals_values = {key: _number(totals.get(key)) for key in TOTAL_NUMBERS}
    subtotals = totals.get("group_subtotals")
    if isinstance(subtotals, list):
        for subtotal in subtotals:
            if isinstance(subtotal, dict):
                _number(subtotal.get("subtotal_quantity"))
                _number(subtotal.get("subtotal_goods_value"))

    validation = {**(document.pop("validation", None) or {}), **(result.get("validation") or {})}
    conflicts = [
        entry for entry in [*(result.get("conflicts") or []), *(document.pop("conflicts", None) or [])]
        if not isinstance(entry, dict) or entry.get("field") not in CHECKS
    ]
    result["validation"], result["conflicts"] = validation, conflicts
    result.setdefault("missing_fields", document.pop("missing_fields", None) or [])

    def compare(field, row, printed, calculated, unit):
        if printed is None or calculated is None:
            return None
        if printed == calculated:
            return True
        conflicts.append({
            "document_id": document.get("document_id"),
            "item_number": row,
            "field": field,
            "printed_value": _json_number(printed),
            "calculated_value": _json_number(calculated),
            "difference": _json_number(calculated - printed),
            "unit": unit,
        })
        return False

    numbers = [{key: _number(item.get(key)) for key in ITEM_NUMBERS} for item in items]
    line_checks = []
    for position, (item, values) in enumerate(zip(items, numbers), 1):
        price, quantity = values["item_unit_price"], values["item_quantity"]
        currency = _unit(item.get("item_unit_price"))
        if price is None or quantity is None or currency is None or currency != _unit(item.get("item_line_amount")):
            line_checks.append(None)
            continue
        row = values["item_number"]
        line_checks.append(compare(
            "item_line_amount", _json_number(row) if row is not None else position,
            values["item_line_amount"], price * quantity, currency.upper(),
        ))
    validation[CHECKS["item_line_amount"]] = (
        False if False in line_checks else True if line_checks and all(line_checks) else None
    )

    for item_key, total_key in (("item_quantity", "total_quantity"), ("item_line_amount", "total_goods_value")):
        field = totals.get(total_key)
        unit = _unit(field)
        amounts = [row[item_key] for row in numbers]
        if unit and amounts and all(value is not None for value in amounts) and all(
            _unit(item.get(item_key)) == unit for item in items
        ):
            validation[CHECKS[total_key]] = compare(
                total_key, None, totals_values[total_key], sum(amounts), field["unit"],
            )
        else:
            validation[CHECKS[total_key]] = None
    return result
