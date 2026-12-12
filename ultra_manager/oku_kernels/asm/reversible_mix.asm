; x64 Windows reversible mix. One uint64 pair per iteration.
; void oku_forward(uint64_t* a, uint64_t* b, uint64_t n)
; rcx = a, rdx = b, r8 = n

OPTION CASEMAP:NONE

PUBLIC oku_forward
PUBLIC oku_reverse

.code

oku_forward PROC
    xor r9, r9
fwd_loop:
    cmp r9, r8
    jae fwd_done
    mov rax, QWORD PTR [rcx + r9*8]
    add QWORD PTR [rdx + r9*8], rax
    mov rax, QWORD PTR [rdx + r9*8]
    rol rax, 7
    xor QWORD PTR [rcx + r9*8], rax
    inc r9
    jmp fwd_loop
fwd_done:
    ret
oku_forward ENDP

oku_reverse PROC
    xor r9, r9
rev_loop:
    cmp r9, r8
    jae rev_done
    mov rax, QWORD PTR [rdx + r9*8]
    rol rax, 7
    xor QWORD PTR [rcx + r9*8], rax
    mov rax, QWORD PTR [rcx + r9*8]
    sub QWORD PTR [rdx + r9*8], rax
    inc r9
    jmp rev_loop
rev_done:
    ret
oku_reverse ENDP

END
