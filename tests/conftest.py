import pytest

from taintedgap.adjust import adjust_by_family
from taintedgap.config import default_config
from taintedgap.data import with_pay
from taintedgap.generate import generate_employees


@pytest.fixture(scope="session")
def config():
    return default_config()


@pytest.fixture(scope="session")
def workforce():
    return with_pay(generate_employees(19))


@pytest.fixture(scope="session")
def adjusted(workforce, config):
    return adjust_by_family(workforce, config, config.rating_column)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    from taintedgap.generate import write_dataset

    out = tmp_path_factory.mktemp("data")
    write_dataset(19, out)
    return out
