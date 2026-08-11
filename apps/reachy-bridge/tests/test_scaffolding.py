def test_buddy_package_importable():
    import buddy

    assert buddy.__doc__ is not None
