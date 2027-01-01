def install(client):
    import ctypes as c
    from ctypes import wintypes as w
    import threading

    u = c.WinDLL("user32", use_last_error=True)
    u.GetForegroundWindow.restype = w.HWND
    u.GetAncestor.argtypes = [w.HWND, w.UINT]
    u.GetAncestor.restype = w.HWND
    u.SetForegroundWindow.argtypes = [w.HWND]
    u.IsWindow.argtypes = [w.HWND]
    previous = None

    def focus():
        nonlocal previous
        root = client.root
        hwnd = u.GetAncestor(root.winfo_id(), 2)
        current = u.GetForegroundWindow()
        if current == hwnd and root.focus_get() == client.entry:
            root.focus_set()
            if previous and u.IsWindow(previous):
                u.SetForegroundWindow(previous)
            previous = None
        else:
            if current != hwnd:
                previous = current
            root.deiconify()
            root.lift()
            u.SetForegroundWindow(hwnd)
            client.entry.focus_force()

    def listen():
        msg = w.MSG()
        keys = {101: ("M", client._toggle_mic), 102: ("K", focus)}
        registered = []
        try:
            for i, (key, fn) in keys.items():
                if u.RegisterHotKey(None, i, 0x4007, ord(key)):
                    registered.append(i)
                    print("Registered Ctrl+Alt+Shift+" + key, flush=True)
                else:
                    print("Hotkey unavailable", key, c.get_last_error(), flush=True)
            while u.GetMessageW(c.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x312 and msg.wParam in registered:
                    client.root.after(0, keys[msg.wParam][1])
        finally:
            for i in registered:
                u.UnregisterHotKey(None, i)

    threading.Thread(target=listen, daemon=True).start()
