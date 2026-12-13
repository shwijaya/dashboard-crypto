"""Buat entri akun untuk layar login dashboard.

Pemakaian:
    python scripts/make_login.py nama@contoh.com
Password diminta lewat prompt (tidak tampil di layar dan tidak tersimpan di riwayat shell).
Keluarannya satu baris {s:...,h:...,i:...}. Tempel baris itu ke dalam window.RK_USERS di index.html,
dipisah koma dari akun lain. Menghapus baris berarti menonaktifkan akun tersebut.

Yang disimpan hanya salt acak dan hash PBKDF2-SHA256 dari "email\\npassword", bukan password-nya.
"""
import getpass
import hashlib
import secrets
import sys

ITER = 210_000


def main():
    if len(sys.argv) != 2 or "@" not in sys.argv[1]:
        sys.exit("Pemakaian: python scripts/make_login.py nama@contoh.com")
    email = sys.argv[1].strip().lower()
    pw = getpass.getpass("Password baru: ")
    if len(pw) < 10:
        sys.exit("Password minimal 10 karakter.")
    if getpass.getpass("Ulangi password: ") != pw:
        sys.exit("Password tidak sama.")
    salt = secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", f"{email}\n{pw}".encode(), bytes.fromhex(salt), ITER).hex()
    print(f"{{s:'{salt}',h:'{h}',i:{ITER}}}")


if __name__ == "__main__":
    main()
