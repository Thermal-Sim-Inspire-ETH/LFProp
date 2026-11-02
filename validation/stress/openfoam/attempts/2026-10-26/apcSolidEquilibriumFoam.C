#include "fvCFD.H"

int main(int argc, char *argv[])
{
    #define NO_CONTROL
    #include "postProcess.H"
    #include "addCheckCaseOptions.H"
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    #include "createControls.H"
    #include "createFields.H"

    const dimensionedScalar omega
    (
        "omega",
        dimless/dimTime,
        733.038285837618
    );
    volVectorField centrifugalAcceleration
    (
        IOobject
        (
            "centrifugalAcceleration",
            runTime.constant(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        sqr(omega)*mesh.C()
    );
    centrifugalAcceleration.replace
    (
        vector::Z,
        dimensionedScalar("zero", dimAcceleration, 0)
    );

    Info<< "\nCalculating displacement field\n" << endl;
    while (runTime.loop())
    {
        Info<< "Iteration: " << runTime.value() << nl << endl;
        #include "readSteadyStressFoamControls.H"

        solve
        (
            fvm::laplacian(2*mu + lambda, Dcorr, "laplacian(DD,Dcorr)")
          + fvc::div(sigmaExp + sigmaD)
          + centrifugalAcceleration
        );

        D += accFac*Dcorr;
        {
            volTensorField gradDcorr(fvc::grad(Dcorr));
            sigmaExp =
                (lambda - mu)*gradDcorr + mu*gradDcorr.T()
              + (lambda*I)*tr(gradDcorr);
            sigmaD +=
                accFac
               *(mu*twoSymm(gradDcorr) + (lambda*I)*tr(gradDcorr));
        }

        if (runTime.writeTime())
        {
            Info<< "Validation relativeCorrection = "
                << accFac*gMax(mag(Dcorr)().primitiveField())
                  /max(gMax(mag(D)().primitiveField()), scalar(1e-30)) << nl;
            Info<< "Validation maxDisplacement = "
                << gMax(mag(D)().primitiveField()) << nl;
            Info<< "Validation cells = " << mesh.nCells() << nl;
        }
        #include "calculateStress.H"
        #include "kineticEnergyLimiter.H"
        runTime.printExecutionTime(Info);
    }
    Info<< "End\n" << endl;
    return 0;
}
