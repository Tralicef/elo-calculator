import pytest
import streamlit as st


@pytest.fixture(autouse=True)
def _sin_cache_de_streamlit():
    """La caché de st.cache_data vive en el proceso: sin esto se filtra entre tests."""
    st.cache_data.clear()
    yield
