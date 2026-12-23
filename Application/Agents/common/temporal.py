"""A dated task with one clock boundary is a deadline marker, not a busy range."""
def is_deadline_marker(item):
    return (item.get('type') == 'task' and bool(item.get('deadline')) and
            (item.get('start_time_in_minutes') is None or item.get('end_time_in_minutes') is None))
