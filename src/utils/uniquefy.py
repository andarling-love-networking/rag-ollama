def remove_dups(list, get_key):
    seen = set()
    result = []
    for item in list:
        if get_key(item) not in seen:
            seen.add(get_key(item))
            result.append(item)
    return result