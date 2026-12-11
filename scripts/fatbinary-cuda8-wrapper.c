/* Windows counterpart of fatbinary-cuda8-wrapper.sh: clang passes CUDA 11+ style --image3=kind=K,sm=N,file=F
 * options; CUDA 8.0's fatbinary.exe takes --image=profile=sm_N|compute_N,file=F. This program sits in the overlay's
 * bin\ as fatbinary.exe, rewrites those options and runs the real CUDA 8.0 fatbinary.exe from ..\cuda8\bin\
 * (or CUDA8_FATBINARY). Build: clang -O2 -o fatbinary.exe fatbinary-cuda8-wrapper.c */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

/* Append one argument to a command line, quoted by the MSVC runtime's rules (backslashes before a quote double). */
static void append_arg(wchar_t * cmd, size_t cap, const wchar_t * arg) {
    size_t n = wcslen(cmd);
    if (n) cmd[n++] = L' ';
    const int quote = arg[0] == 0 || wcspbrk(arg, L" \t\"") != NULL;
    if (quote) cmd[n++] = L'"';
    for (const wchar_t * p = arg;; ++p) {
        size_t bs = 0;
        while (*p == L'\\') { ++bs; ++p; }
        if (*p == 0) { if (quote) bs *= 2; while (bs-- && n + 2 < cap) cmd[n++] = L'\\'; break; }
        if (*p == L'"') { bs = bs * 2 + 1; }
        while (bs-- && n + 2 < cap) cmd[n++] = L'\\';
        if (n + 2 < cap) cmd[n++] = *p;
    }
    if (quote && n + 1 < cap) cmd[n++] = L'"';
    cmd[n] = 0;
}

/* --image3=kind=elf,sm=21,file=X -> --image=profile=sm_21,file=X ; kind=ptx -> compute_21. Returns 0 if not image3. */
static int translate(const wchar_t * arg, wchar_t * out, size_t cap) {
    const wchar_t * pre = L"--image3=";
    if (wcsncmp(arg, pre, wcslen(pre)) != 0) return 0;
    const wchar_t * spec = arg + wcslen(pre);
    const wchar_t * kind = wcsstr(spec, L"kind=");
    const wchar_t * sm   = wcsstr(spec, L"sm=");
    const wchar_t * file = wcsstr(spec, L"file=");
    if (!kind || !sm || !file) return -1;
    wchar_t k[16] = {0}; int smv = _wtoi(sm + 3);
    swscanf(kind + 5, L"%15[a-z]", k);
    if (smv <= 0 || !k[0]) return -1;
    _snwprintf(out, cap, L"--image=profile=%ls_%d,file=%ls", wcscmp(k, L"ptx") == 0 ? L"compute" : L"sm", smv, file + 5);
    out[cap - 1] = 0;
    return 1;
}

int wmain(int argc, wchar_t ** argv) {
    static wchar_t real[MAX_PATH * 2], cmd[32768], buf[4096];
    DWORD len = GetEnvironmentVariableW(L"CUDA8_FATBINARY", real, MAX_PATH * 2);
    if (len == 0 || len >= MAX_PATH * 2) {
        len = GetModuleFileNameW(NULL, real, MAX_PATH * 2);
        if (len == 0 || len >= MAX_PATH * 2) { fwprintf(stderr, L"fatbinary wrapper: cannot find own path\n"); return 2; }
        wchar_t * slash = wcsrchr(real, L'\\');
        if (!slash) { fwprintf(stderr, L"fatbinary wrapper: bad own path\n"); return 2; }
        slash[1] = 0;
        wcsncat(real, L"..\\cuda8\\bin\\fatbinary.exe", MAX_PATH * 2 - wcslen(real) - 1);
    }
    if (GetFileAttributesW(real) == INVALID_FILE_ATTRIBUTES) {
        fwprintf(stderr, L"fatbinary wrapper: CUDA 8.0 fatbinary not found: %ls\n", real); return 2;
    }
    cmd[0] = 0;
    append_arg(cmd, 32768, real);
    for (int i = 1; i < argc; ++i) {
        int t = translate(argv[i], buf, 4096);
        if (t < 0) { fwprintf(stderr, L"unsupported fatbinary argument: %ls\n", argv[i]); return 2; }
        append_arg(cmd, 32768, t ? buf : argv[i]);
    }
    STARTUPINFOW si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si); si.cb = sizeof si; ZeroMemory(&pi, sizeof pi);
    if (!CreateProcessW(real, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        fwprintf(stderr, L"fatbinary wrapper: CreateProcess failed (%lu)\n", GetLastError()); return 2;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    return (int)code;
}
