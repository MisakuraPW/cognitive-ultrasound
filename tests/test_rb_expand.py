import pytest
from cognitive_ultrasound.rb_expand import expansion

def test_no_reused_or_selection_cases():
    f=list(range(500))
    e=expansion(f,f[204:300],f[104:204])
    assert e==f[300:]+f[:104]
    with pytest.raises(ValueError):expansion(f,f[203:299],f[104:204])
    with pytest.raises(ValueError):expansion(f,f[204:300],f[103:203])
