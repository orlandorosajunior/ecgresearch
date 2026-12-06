"""
manage_users.py
Linha de comando para administrar os usuários do ECG Vet Advisor
(config/users.json). Rode a partir da pasta do projeto.

Exemplos:
  python manage_users.py list
  python manage_users.py add --username joana --password "minhaSenha123" --role treinador --nome "Joana Silva"
  python manage_users.py add --username pedro  --password "outraSenha456" --role usuario  --nome "Pedro Souza"
  python manage_users.py passwd --username joana --password "novaSenha789"
  python manage_users.py remove --username pedro
  python manage_users.py toml --username joana --password "senha" --role treinador --nome "Joana"   (trecho para os secrets do Streamlit Cloud)
"""
import argparse

from src.auth import add_or_update_user, remove_user, list_users, load_users, secrets_toml_entry, ROLES, USERS_PATH_DEFAULT


def main():
    parser = argparse.ArgumentParser(description="Gerencia usuários do ECG Vet Advisor.")
    parser.add_argument("--path", default=USERS_PATH_DEFAULT, help="Caminho do arquivo de usuários")
    sub = parser.add_subparsers(dest="comando", required=True)

    p_list = sub.add_parser("list", help="Lista os usuários cadastrados")

    p_add = sub.add_parser("add", help="Cria ou atualiza um usuário")
    p_add.add_argument("--username", required=True)
    p_add.add_argument("--password", required=True)
    p_add.add_argument("--role", required=True, choices=ROLES,
                        help="'treinador' = acessa a aba de treinamento; 'usuario' = só analisa exames")
    p_add.add_argument("--nome", default="")

    p_passwd = sub.add_parser("passwd", help="Troca a senha de um usuário existente")
    p_passwd.add_argument("--username", required=True)
    p_passwd.add_argument("--password", required=True)

    p_toml = sub.add_parser("toml", help="Gera o trecho [users.<login>] para colar nos secrets do Streamlit Cloud")
    p_toml.add_argument("--username", required=True)
    p_toml.add_argument("--password", required=True)
    p_toml.add_argument("--role", required=True, choices=ROLES)
    p_toml.add_argument("--nome", default="")

    p_remove = sub.add_parser("remove", help="Remove um usuário")
    p_remove.add_argument("--username", required=True)

    args = parser.parse_args()

    if args.comando == "list":
        users = list_users(args.path)
        if not users:
            print("Nenhum usuário cadastrado.")
        for username, info in users.items():
            print(f"  {username:<20} {info['role']:<10} {info['nome']}")

    elif args.comando == "add":
        add_or_update_user(args.username, args.password, args.role, args.nome, args.path)
        print(f"Usuário '{args.username}' salvo com perfil '{args.role}'.")

    elif args.comando == "passwd":
        users = load_users(args.path)
        if args.username not in users:
            print(f"Usuário '{args.username}' não existe.")
            return
        role = users[args.username]["role"]
        nome = users[args.username].get("nome", args.username)
        add_or_update_user(args.username, args.password, role, nome, args.path)
        print(f"Senha de '{args.username}' atualizada.")

    elif args.comando == "toml":
        print(secrets_toml_entry(args.username, args.password, args.role, args.nome))

    elif args.comando == "remove":
        ok = remove_user(args.username, args.path)
        print(f"Usuário '{args.username}' removido." if ok else f"Usuário '{args.username}' não existe.")


if __name__ == "__main__":
    main()
