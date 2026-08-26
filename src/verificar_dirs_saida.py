from pathlib import Path
import sys

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import verificar_dirs_saida


def main():
    """
        Testa se as pastas de saída (extração e avaliações) são acessíveis e
        graváveis. Tenta criar cada pasta e escrever/apagar um arquivo de teste.

        Se alguma falhar, exibe como corrigir e encerra com código de saída 1
        (para o programa não prosseguir sem permissão).
    """
    print("Verificando pastas de saída (tentando criar e escrever)...")
    print()

    resultado = verificar_dirs_saida()
    ok_total = True

    for chave in ('extracao', 'avaliacoes'):
        ok, caminho, erro = resultado[chave]
        if ok:
            print(f"[OK] {chave:<10} gravável em: {caminho}")
        else:
            print(f"[ERRO] {chave:<10} {caminho} -> {erro}")
            ok_total = False

    print()
    if not ok_total:
        print("Não é possível escrever nas pastas de saída. Na VPS, crie com permissão:")
        print("  sudo mkdir -p /extracao /avaliacoes")
        print("  sudo chown -R $USER /extracao /avaliacoes")
        print("(ou rode o pipeline como root.)")
        sys.exit(1)

    print("OK: pastas de saída acessíveis e graváveis.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    main()