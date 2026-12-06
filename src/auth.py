"""
auth.py
Controle de usuários simples, em arquivo local (sem banco de dados).

Dois perfis:
  - "treinador": acessa a aba de treinamento (adicionar exames ao dataset,
    escolher features, treinar e carregar modelos salvos) E a aba de
    análise de novo exame.
  - "usuario": acessa SOMENTE a aba de análise de novo exame. O último
    modelo treinado (mais recente em models/history.json) é carregado
    automaticamente para ele — não precisa (e não consegue) treinar nada.

As senhas nunca são guardadas em texto puro: salvamos hash + salt
(PBKDF2-HMAC-SHA256). O arquivo de usuários é criado automaticamente na
primeira execução com duas contas de exemplo (troque as senhas depois,
veja manage_users.py).
"""
import json
import os
import hashlib
import secrets

USERS_PATH_DEFAULT = "config/users.json"
ROLES = ("treinador", "usuario")

_PBKDF2_ITERATIONS = 200_000


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERATIONS
    ).hex()
    return digest, salt


def _verify_password(password: str, salt: str, expected_hash: str) -> bool:
    digest, _ = _hash_password(password, salt)
    return secrets.compare_digest(digest, expected_hash)


def _default_users() -> dict:
    admin_hash, admin_salt = _hash_password("admin123")
    user_hash, user_salt = _hash_password("usuario123")
    return {
        "admin": {
            "nome": "Administrador",
            "role": "treinador",
            "hash": admin_hash,
            "salt": admin_salt,
        },
        "usuario": {
            "nome": "Usuário",
            "role": "usuario",
            "hash": user_hash,
            "salt": user_salt,
        },
    }


def _users_from_secrets():
    """Usuários definidos nos *secrets* do Streamlit (seção [users.<login>]
    com nome, role, hash e salt), ou None se não houver. Em hospedagem com
    disco temporário (Streamlit Cloud) esta é a forma de os usuários e
    senhas sobreviverem a reinícios."""
    try:
        import streamlit as st
        bruto = st.secrets.get("users")
        if not bruto:
            return None
        users = {}
        for login, v in dict(bruto).items():
            v = dict(v)
            if v.get("role") not in ROLES or not v.get("hash") or not v.get("salt"):
                raise RuntimeError(f"Usuário '{login}' nos secrets precisa de role ({'/'.join(ROLES)}), hash e salt.")
            users[str(login)] = {"nome": v.get("nome", str(login)), "role": v["role"],
                                 "hash": v["hash"], "salt": v["salt"]}
        return users
    except RuntimeError:
        raise
    except Exception:
        return None  # sem streamlit, sem secrets.toml, etc.


def users_in_secrets() -> bool:
    return _users_from_secrets() is not None


def secrets_toml_entry(username: str, password: str, role: str, nome: str = "") -> str:
    """Trecho TOML para colar nos secrets do Streamlit Cloud."""
    if role not in ROLES:
        raise ValueError(f"Perfil inválido: {role!r}.")
    digest, salt = _hash_password(password)
    return (f'[users.{username}]\nnome = "{nome or username}"\nrole = "{role}"\n'
            f'hash = "{digest}"\nsalt = "{salt}"\n')


def _bloquear_se_secrets(path):
    if path == USERS_PATH_DEFAULT and users_in_secrets():
        raise RuntimeError("Os usuários vêm dos secrets do Streamlit e não podem ser alterados pelo app. "
                           "Gere o trecho com a ferramenta de hash e atualize os secrets.")


def load_users(path: str = USERS_PATH_DEFAULT) -> dict:
    """Carrega o arquivo de usuários, criando um padrão (com senhas de
    exemplo — TROQUE-AS) se ainda não existir."""
    if path == USERS_PATH_DEFAULT:
        do_secrets = _users_from_secrets()
        if do_secrets is not None:
            return do_secrets
    conteudo = ""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            conteudo = f.read()
    # remove bytes nulos / caracteres de controle que alguns editores e zips deixam
    limpo = "".join(ch for ch in conteudo if ch >= " " or ch in "\n\r\t").strip().lstrip("\ufeff")
    if limpo:
        try:
            return json.loads(limpo)
        except json.JSONDecodeError as e:
            if '"hash"' in limpo:
                # Pode conter usuários reais: não sobrescreve (recriar o padrão
                # reabriria o acesso com senha conhecida).
                raise RuntimeError(
                    f"O arquivo de usuários '{path}' não é um JSON válido ({e}). "
                    "Corrija ou apague o arquivo para que o padrão seja recriado."
                ) from None
            # Lixo sem nenhum usuário dentro: nada a proteger, trata como vazio.
    # arquivo ausente, vazio ou só com lixo: cria o padrão
    users = _default_users()
    save_users(users, path)
    return users


def save_users(users: dict, path: str = USERS_PATH_DEFAULT):
    _bloquear_se_secrets(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


def authenticate(username: str, password: str, path: str = USERS_PATH_DEFAULT):
    """Retorna {"username", "nome", "role"} se as credenciais forem
    válidas, ou None caso contrário."""
    if not username or not password:
        return None
    users = load_users(path)
    user = users.get(username)
    if not user:
        return None
    if not _verify_password(password, user["salt"], user["hash"]):
        return None
    return {"username": username, "nome": user.get("nome", username), "role": user["role"]}


def add_or_update_user(username: str, password: str, role: str, nome: str = "", path: str = USERS_PATH_DEFAULT):
    if role not in ROLES:
        raise ValueError(f"Perfil inválido: {role!r}. Use um de {ROLES}.")
    users = load_users(path)
    digest, salt = _hash_password(password)
    users[username] = {"nome": nome or username, "role": role, "hash": digest, "salt": salt}
    save_users(users, path)


MIN_PASSWORD_LEN = 6


def change_password(username: str, new_password: str, path: str = USERS_PATH_DEFAULT):
    """Troca a senha de um usuário EXISTENTE, mantendo nome e perfil.
    Levanta ValueError se o usuário não existir ou a senha for curta."""
    if len(new_password or "") < MIN_PASSWORD_LEN:
        raise ValueError(f"A senha deve ter pelo menos {MIN_PASSWORD_LEN} caracteres.")
    users = load_users(path)
    if username not in users:
        raise ValueError(f"Usuário inexistente: {username!r}.")
    digest, salt = _hash_password(new_password)
    users[username]["hash"], users[username]["salt"] = digest, salt
    save_users(users, path)


def remove_user(username: str, path: str = USERS_PATH_DEFAULT):
    users = load_users(path)
    if username in users:
        del users[username]
        save_users(users, path)
        return True
    return False


def list_users(path: str = USERS_PATH_DEFAULT) -> dict:
    """Retorna {username: {"nome", "role"}} — nunca inclui hash/salt."""
    users = load_users(path)
    return {u: {"nome": v.get("nome", u), "role": v["role"]} for u, v in users.items()}
