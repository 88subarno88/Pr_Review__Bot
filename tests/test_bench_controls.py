"""Clean controls change no behaviour."""

import textwrap

from bench.controls import add_docstring, add_return_annotation, rename_local

FUNC = textwrap.dedent(
    """
    def total(order, tax):
        result = 0
        for item in order.items:
            result += item.price * item.qty
        order.result = result
        return round(result * (1 + tax), 2)
    """
).lstrip()


def run(code, *args):
    namespace = {}
    exec(code, namespace)
    return namespace["total"](*args)


class Order:
    def __init__(self, items):
        self.items, self.result = items, None


class Item:
    def __init__(self, price, qty):
        self.price, self.qty = price, qty


def test_rename_local_renames_every_use_and_nothing_else():
    renamed = rename_local(FUNC)
    assert "item.price" not in renamed and "entry.price" in renamed
    assert "order.result = " in renamed  # an attribute named like the variable stays
    order = Order([Item(2.0, 3), Item(1.5, 2)])
    assert run(renamed, order, 0.1) == run(FUNC, Order(order.items), 0.1)


def test_rename_local_skips_functions_that_introspect():
    assert rename_local("def f():\n    x = 1\n    return locals()\n") is None


def test_rename_local_avoids_a_name_already_in_use():
    code = "def f():\n    data = 1\n    payload = 2\n    return data + payload\n"
    # data -> payload would clash, so the next name is renamed instead.
    assert rename_local(code) == (
        "def f():\n    data = 1\n    payload_value = 2\n    return data + payload_value\n"
    )


def test_add_docstring_from_the_name():
    out = add_docstring(FUNC)
    assert out.splitlines()[1] == '    """Total."""'
    assert add_docstring(out) is None  # already has one


def test_add_return_annotation_only_without_a_returned_value():
    code = "def log(msg):\n    print(msg)\n    return\n"
    assert add_return_annotation(code).startswith("def log(msg) -> None:")
    assert add_return_annotation(FUNC) is None
    gen = "def g():\n    def inner():\n        return 1\n    yield inner\n"
    assert add_return_annotation(gen) is None
