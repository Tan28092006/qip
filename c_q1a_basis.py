"""Middle-row lower certificate: 65-digit stationary point, then rational
feasible projectors and an exact comparison in Q(sqrt(3))."""
import mpmath as mp
import sympy as s

mp.mp.dps = 65
I = s.I
paulis = [s.Matrix([[0,1],[1,0]]), s.Matrix([[0,-I],[I,0]]), s.diag(1,-1)]
kron = s.kronecker_product


def circle(outer):
    return s.eye(4)/4 + sum(((int(i==j)-outer[i,j])*kron(x,y)
                             for i,x in enumerate(paulis) for j,y in enumerate(paulis)),
                            s.zeros(4))/8


def ensemble(sign):
    first = s.Matrix([[1,sign,0],[sign,1,0],[0,0,0]])/2
    second = s.Matrix([[0,0,0],[0,2+s.sqrt(3),sign],[0,sign,2-s.sqrt(3)]])/4
    return kron(circle(first), circle(second))


# Original pairing is (A0,B0,A1,B1); reorder to (A0,A1,B0,B1).
order = [8*(i//8)+2*((i//4)%2)+4*((i//2)%2)+i%2 for i in range(16)]
delta = (ensemble(1)-ensemble(-1)).extract(order,order)
base = [kron(s.Matrix([1,x]),s.Matrix([1,-I]))/2 for x in (1,-1)]
base += [kron(s.Matrix([1,I*x]),s.Matrix([1,I]))/2 for x in (1,-1)]
zz = s.diag(1,-1,-1,1)


def exact_branch(v, t):
    u = (s.eye(4)+I*t*zz)*v
    K = kron(u, s.eye(4))
    return (K.H*delta*K/(1+t*t)).applyfunc(s.expand_complex).applyfunc(s.simplify)


def mpmatrix(M):
    return mp.matrix([[mp.mpc(str(s.re(z).evalf(72)),str(s.im(z).evalf(72)))
                       for z in row] for row in M.tolist()])


# Polynomial coefficients of (1+t^2)D(t), obtained by polarization.
constant = mpmatrix(exact_branch(base[0], 0))
plus = mpmatrix(exact_branch(base[0], 1))
minus = mpmatrix(exact_branch(base[0], -1))


def spectrum(gamma):
    t = mp.tan(gamma)
    d = (constant+t*(plus-minus)+t*t*(plus+minus-constant))/(1+t*t)
    return mp.eighe(d, eigvals_only=True)


def value(gamma):
    return sum(abs(e) for e in spectrum(gamma))


if __name__ == "__main__":
    g = mp.findroot(lambda x: mp.diff(value,x), mp.mpf(".0373"))
    print("stationary gamma =",mp.nstr(g,55))
    print("norm and achieved p =",mp.nstr(value(g),55),mp.nstr(mp.mpf(".5")+value(g),55))
    print("branch eigenvalues =",[mp.nstr(e,24) for e in spectrum(g)])
    # The chosen t gives an exact orthonormal basis for any rational t.
    t = s.Rational(mp.nstr(mp.tan(g),38))
    total = s.Rational(1,2)
    def rational(z):
        return s.Rational(mp.nstr(z.real,32)) + I*s.Rational(mp.nstr(z.imag,32))
    for v in base:
        d = exact_branch(v,t)
        ev, U = mp.eighe(mpmatrix(d))
        cols = [j for j in range(4) if ev[j]>0]
        A = s.Matrix([[rational(U[i,j]) for j in cols] for i in range(4)])
        proj = A*(A.H*A).inv()*A.H
        total += (proj*d).trace().expand(complex=True)/2
    target = s.Rational("0.6262420370305086838146523773434898447")
    gap = s.expand(total-target)
    a, b = gap.coeff(s.sqrt(3),0), gap.coeff(s.sqrt(3),1)
    assert a.is_Rational and b.is_Rational and gap == a+b*s.sqrt(3)
    assert (a>=0 and b>=0 and a+b>0 or
            a>0 and b<0 and a*a>3*b*b or b>0 and a<0 and 3*b*b>a*a)
    print("exact feasible p exceeds", target.evalf(37), "by",gap.evalf(6))
